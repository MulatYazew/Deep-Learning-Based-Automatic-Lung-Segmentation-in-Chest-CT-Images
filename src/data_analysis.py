"""Cohort-level analysis: metadata audit with denominators, CT/RTSTRUCT pairing and reference audit, hidden-test
inventory (header + hashes), per-case reconstruction QC (G1/G2 values) and the anatomical-landmark orientation rules
(G3).

May import ``preprocessing`` (body mask for landmarks; approved structure adaptation D-STRUCTURE).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage as ndi

from config.config import Config
from src import dicom_reader, geometry, preprocessing, rtstruct_reader, utils
from src.geometry import AXIS_GROUP


# ------------------------------------------------------------------ metadata
def metadata_audit(meta: pd.DataFrame) -> Dict[str, Any]:
    """Patients, per-patient CT/RT/study counts, duplicated series, missingness (with denominators)."""
    per = meta.groupby("PatientID").agg(n_ct=("Modality", lambda s: (s == "CT").sum()),
                                        n_rt=("Modality", lambda s: (s == "RTSTRUCT").sum()),
                                        n_study=("StudyInstanceUID", "nunique"))
    miss = pd.DataFrame({"field": meta.columns, "missing": meta.isna().sum().values, "denominator": len(meta)})
    return dict(n_patients=int(meta["PatientID"].nunique()),
                structure_ok=bool(((per.n_ct == 1) & (per.n_rt == 1) & (per.n_study == 1)).all()),
                n_dup_series=int(meta["SeriesInstanceUID"].duplicated().sum()),
                missingness=miss[miss["missing"] > 0].reset_index(drop=True),
                completion=meta["completion_status"].value_counts().to_dict() if "completion_status" in meta else {},
                rt_manufacturers=meta[meta.Modality == "RTSTRUCT"]["Manufacturer"].value_counts(dropna=False).to_dict())


def rtstruct_audit(cfg: Config, dindex: pd.DataFrame, patients: Sequence[str]) -> pd.DataFrame:
    """Per patient: RT references (series, FoR, SOPs), contour types, lung contour-plane distance to CT slices."""
    root, rows = Path(cfg.root), []
    for pid in patients:
        di = dindex[dindex.PatientID == pid]
        ct = di[di.Modality == "CT"]; rt = di[di.Modality == "RTSTRUCT"]
        if len(rt) != 1 or ct["SeriesInstanceUID"].nunique() != 1:
            raise ValueError(f"{pid}: expected 1 RTSTRUCT and 1 CT series")
        ct_z = np.array(sorted(float(pydicom.dcmread(root / p, stop_before_pixels=True).ImagePositionPatient[2])
                               for p in ct["path"]))
        r = rtstruct_reader.inspect_rtstruct(root / rt.iloc[0]["path"], ct.iloc[0]["SeriesInstanceUID"],
                                             ct.iloc[0]["FrameOfReferenceUID"], set(ct["SOPInstanceUID"]), ct_z)
        rows.append(dict(PatientID=pid, n_ct_slices=len(ct_z), **r))
    return pd.DataFrame(rows)


def hidden_inventory(cfg: Config) -> pd.DataFrame:
    """Header-only inventory of the hidden-test folders + SHA-256 of file and voxel array (never modifies)."""
    import nibabel as nib
    rows = []
    for p in sorted(cfg.path("hidden_dir").iterdir()):
        if not p.is_dir():
            continue
        ctf = p / cfg.hidden_ct_name
        r: Dict[str, Any] = dict(patient=p.name, has_ct=ctf.exists(),
                                 files="|".join(sorted(x.name for x in p.iterdir() if not x.name.startswith("."))))
        if ctf.exists():
            img = nib.load(str(ctf)); a = np.asanyarray(img.dataobj); h = img.header
            r.update(sha256_file=utils.sha256_file(ctf),
                     sha256_array=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                     shape=str(a.shape), dtype=str(a.dtype), zooms=str(tuple(float(z) for z in h.get_zooms())),
                     qform_code=int(h["qform_code"]), sform_code=int(h["sform_code"]),
                     hu_min=float(a.min()), hu_max=float(a.max()), finite=bool(np.isfinite(a).all()))
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ reconstruction QC
def reconstruct_case(cfg: Config, pid: str, dindex: pd.DataFrame) -> Dict[str, Any]:
    """DICOM → processed-case cache + one QC row (G1 CT checks, G2 mask checks)."""
    root = Path(cfg.root)
    di = dindex[dindex.PatientID == pid]
    ct = dicom_reader.load_ct_series([root / p for p in di[di.Modality == "CT"]["path"]])
    masks, qc = rtstruct_reader.rasterise_lungs(root / di[di.Modality == "RTSTRUCT"].iloc[0]["path"], ct.affine,
                                                ct.image_hu.shape, float(ct.spacing[2]))
    dicom_reader.save_case(cfg, pid, ct, masks)
    lung = ((masks["Lung_L"] > 0) | (masks["Lung_R"] > 0)).astype(np.uint8)
    hu = ct.image_hu
    vox_l = geometry.voxel_volume_mm3(ct.affine) / 1e6
    cen = {roi: geometry.apply_affine(ct.affine, np.argwhere(masks[roi] > 0).mean(0)[None])[0] for roi in masks}
    body = preprocessing.body_mask(hu, cfg.body_threshold_hu, cfg.body_opening_iter)
    outside = (~body) & (hu >= -1024)
    _, ncomp = ndi.label(lung, structure=np.ones((3, 3, 3), bool))
    lung_hu = hu[lung > 0]
    row = dict(PatientID=pid, site=pid.split("-")[2], shape=str(hu.shape),
               axis_codes="".join(geometry.lps_codes_from_affine(ct.affine)),
               spacing_mm=str(tuple(np.round(ct.spacing, 4))), **{f"ct_{k}": v for k, v in ct.checks.items()},
               lungL_x_mm=float(cen["Lung_L"][0]), lungR_x_mm=float(cen["Lung_R"][0]),
               lung_volume_L=float(lung.sum() * vox_l), lung_mean_hu=float(lung_hu.mean()),
               lung_frac_above_m300=float((lung_hu > -300).mean()), lung_components_26=int(ncomp),
               air_median_hu=float(np.median(hu[outside])) if outside.any() else np.nan,
               frac_below_m1024=float((hu < -1024).mean()))
    for roi, q in qc.items():
        for k, v in q.items():
            row[f"{roi}_{k}"] = json.dumps(v) if isinstance(v, dict) else v
    return row


# ------------------------------------------------------------------ orientation landmarks (G3)
def rough_lungs(ct_hu: np.ndarray, body: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Input-only rough lung mask for landmarks (air < −400 HU inside the filled body, components > 50 mL)."""
    air = (ct_hu < -400) & body
    lab, n = ndi.label(air)
    if n == 0:
        return air
    sizes = np.bincount(lab.ravel()) * float(np.prod(spacing)) / 1000.0
    sizes[0] = 0
    return np.isin(lab, np.where(sizes > 50)[0])


def landmark_orientation(ct_hu: np.ndarray, spacing: Sequence[float], ds: int = 2) -> Dict[str, Any]:
    """Anatomical axis codes from image content only (axis 2 = slice axis). Rules:
    1 LR axis = in-plane axis with larger body extent; 2 posterior = bone (>250 HU) centroid offset;
    3 (primary) heart: mediastinal soft tissue (−200…200 HU) between the lungs at 20–80 % of lung height lies on the
    patient's LEFT; 3a (auxiliary) right lung larger; 4 superior: lung-volume centroid in the inferior half.
    Computed at `ds`× in-plane downsampling with the body-mask opening scaled to keep its physical size."""
    ct = np.asarray(ct_hu[::ds, ::ds, :], np.float32)
    sp = np.asarray(spacing, float) * np.array([ds, ds, 1])
    body = preprocessing.body_mask(ct, opening_iter=max(1, 2 // ds))
    ext = []
    for ax in (0, 1):
        lens = body.any(axis=1 - ax).sum(0) * sp[ax]
        ext.append(float(np.median(lens[lens > 0])))
    lr_ax = int(np.argmax(ext)); ap_ax = 1 - lr_ax
    bone = (ct > 250) & body
    ap_offset_mm = float((np.argwhere(bone)[:, ap_ax].mean() - np.argwhere(body)[:, ap_ax].mean()) * sp[ap_ax])
    ap_code = "P" if ap_offset_mm > 0 else "A"
    lungs = rough_lungs(ct, body, sp)
    pts = np.argwhere(lungs)
    lr_c = pts[:, lr_ax]
    lr_lung_offset_mm = float((lr_c.mean() - 0.5 * (lr_c.min() + lr_c.max())) * sp[lr_ax])
    ctT, luT = (ct, lungs) if lr_ax == 0 else (ct.transpose(1, 0, 2), lungs.transpose(1, 0, 2))
    z = np.where(luT.any((0, 1)))[0]; z0, H = z.min(), z.max() - z.min()
    offs: List[float] = []
    for k in range(z0 + int(0.2 * H), z0 + int(0.8 * H)):
        Lk = luT[:, :, k]
        if Lk.sum() < 20:
            continue
        cols = np.where(Lk.any(1))[0]; cen = (cols.min() + cols.max()) / 2
        for j in range(Lk.shape[1]):
            r = np.where(Lk[:, j])[0]
            if len(r) < 2:
                continue
            g = np.diff(r); a = int(g.argmax())
            if g[a] < 3:
                continue
            seg = ctT[r[a] + 1:r[a + 1], j, k]
            idx = np.arange(r[a] + 1, r[a + 1])[(seg > -200) & (seg < 200)]
            offs.extend((idx - cen) * sp[lr_ax])
    heart_offset_mm = float(np.mean(offs)) if offs else float("nan")
    lr_code = "L" if heart_offset_mm > 0 else "R"
    zz = pts[:, 2]
    zrel = float((zz.mean() - zz.min()) / max(zz.max() - zz.min(), 1))
    codes = [None, None, "S" if zrel < 0.5 else "I"]
    codes[lr_ax] = lr_code; codes[ap_ax] = ap_code
    return dict(codes="".join(codes), lr_axis=lr_ax, body_extent_mm=ext, ap_bone_offset_mm=ap_offset_mm,
                heart_offset_mm=heart_offset_mm, lr_lung_offset_mm=lr_lung_offset_mm,
                lr_lungsize_code="L" if lr_lung_offset_mm < 0 else "R", si_centroid_rel=zrel,
                rough_lung_L=float(lungs.sum() * np.prod(sp) / 1e6))


RULES = {0: "LR sign (heart left) [primary]", 1: "AP sign (bone posterior)", 2: "SI sign (lung centroid toward base)"}


def landmark_rule_accuracy(lm: pd.DataFrame) -> Dict[str, Tuple[int, int]]:
    """Per-rule (correct, total) on LCTSC cases with known DICOM codes (columns codes, true_codes, lr_axis...)."""
    def grp(codes, g):
        return [c for c in codes if AXIS_GROUP[c] == g][0]
    ok = {
        "LR/AP axis (body width)": lm.apply(lambda r: r["lr_axis"] == [i for i, c in enumerate(r["true_codes"])
                                                                     if c in "LR"][0], axis=1),
        RULES[1]: lm.apply(lambda r: grp(r["codes"], 1) == grp(r["true_codes"], 1), axis=1),
        RULES[0]: lm.apply(lambda r: grp(r["codes"], 0) == grp(r["true_codes"], 0), axis=1),
        "LR sign (right lung larger) [auxiliary]": lm.apply(lambda r: r["lr_lungsize_code"] == grp(r["true_codes"], 0),
                                                            axis=1),
        RULES[2]: lm.apply(lambda r: grp(r["codes"], 2) == grp(r["true_codes"], 2), axis=1),
    }
    return {k: (int(v.sum()), len(v)) for k, v in ok.items()}


def binom_tail(n: int, k: int, p: float) -> float:
    """P(X ≥ k), X ~ Binomial(n, p): probability that ≥ k of n cases vote for the wrong orientation."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def hidden_consensus(hid: pd.DataFrame, acc: Dict[str, Tuple[int, int]]) -> Tuple[Tuple[str, str, str], Dict[str, Any]]:
    """Per-axis majority over hidden cases and the binomial probability that it is wrong, using the LCTSC-measured
    error rate of the rule deciding that axis (never assumed below 1/(2n))."""
    n = len(hid)
    consensus, p_wrong = [], {}
    for ax in range(3):
        top = hid["codes"].str[ax].value_counts()
        consensus.append(top.index[0])
        ok_, tot = acc[RULES[AXIS_GROUP[top.index[0]]]]
        err = max(1 - ok_ / tot, 1 / (2 * tot))
        p_wrong[f"axis{ax}={top.index[0]}"] = dict(votes=f"{int(top.iloc[0])}/{n}", rule_error=round(err, 3),
                                                   p_majority_wrong=binom_tail(n, int(top.iloc[0]), err))
    return tuple(consensus), p_wrong


def verify_cached_case(cfg: Config, pid: str, dindex: pd.DataFrame) -> Dict[str, Any]:
    """Rebuild one case from DICOM with the CURRENT modules (nothing written) and compare with the processed-case
    cache: proves that cached G1/G2 rows were produced by code identical in effect to the current package."""
    root = Path(cfg.root)
    di = dindex[dindex.PatientID == pid]
    ct = dicom_reader.load_ct_series([root / p for p in di[di.Modality == "CT"]["path"]])
    masks, _ = rtstruct_reader.rasterise_lungs(root / di[di.Modality == "RTSTRUCT"].iloc[0]["path"], ct.affine,
                                               ct.image_hu.shape, float(ct.spacing[2]))
    z = dicom_reader.read_case_file(cfg, pid)
    return dict(PatientID=pid,
                hu_max_abs_diff=float(np.abs(np.round(ct.image_hu) - z["image_hu"].astype(np.float32)).max()),
                lung_left_equal=bool(np.array_equal(masks["Lung_L"], z["lung_left"])),
                lung_right_equal=bool(np.array_equal(masks["Lung_R"], z["lung_right"])),
                affine_max_abs_diff=float(np.abs(ct.affine - z["affine"]).max()))
