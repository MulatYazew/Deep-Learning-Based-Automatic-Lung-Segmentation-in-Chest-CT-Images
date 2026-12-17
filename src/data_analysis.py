"""Cohort-level analysis: metadata audit with denominators, CT/RTSTRUCT pairing and reference audit, hidden-test
inventory (header + hashes), release comparison, intensity-clipping signature, exact-duplicate search, per-case
reconstruction QC and the anatomical-landmark orientation rules.

Imports ``preprocessing`` only for the body mask used by the landmark rules.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage as ndi

from config.config import Config
from src import dicom_reader, geometry, preprocessing, rtstruct_reader, utils
from src.geometry import AXIS_GROUP


# ------------------------------------------------------------------ metadata
def metadata_audit(meta: pd.DataFrame) -> dict[str, Any]:
    """Patients, per-patient CT/RT/study counts, duplicated series, missingness (with denominators)."""
    per = meta.groupby("PatientID").agg(
        n_ct=("Modality", lambda s: (s == "CT").sum()),
        n_rt=("Modality", lambda s: (s == "RTSTRUCT").sum()),
        n_study=("StudyInstanceUID", "nunique"),
    )
    miss = pd.DataFrame({"field": meta.columns, "missing": meta.isna().sum().values, "denominator": len(meta)})
    return dict(
        n_patients=int(meta["PatientID"].nunique()),
        structure_ok=bool(((per.n_ct == 1) & (per.n_rt == 1) & (per.n_study == 1)).all()),
        n_dup_series=int(meta["SeriesInstanceUID"].duplicated().sum()),
        missingness=miss[miss["missing"] > 0].reset_index(drop=True),
        completion=meta["completion_status"].value_counts().to_dict() if "completion_status" in meta else {},
        rt_manufacturers=meta[meta.Modality == "RTSTRUCT"]["Manufacturer"].value_counts(dropna=False).to_dict(),
    )


def rtstruct_audit(cfg: Config, dindex: pd.DataFrame, patients: Sequence[str]) -> pd.DataFrame:
    """Per patient: RT references (series, FoR, SOPs), contour types, lung contour-plane distance to CT slices."""
    root, rows = Path(cfg.root), []
    for pid in patients:
        di = dindex[dindex.PatientID == pid]
        ct = di[di.Modality == "CT"]
        rt = di[di.Modality == "RTSTRUCT"]
        if len(rt) != 1 or ct["SeriesInstanceUID"].nunique() != 1:
            raise ValueError(f"{pid}: expected 1 RTSTRUCT and 1 CT series")
        ct_z = np.array(
            sorted(
                float(pydicom.dcmread(root / p, stop_before_pixels=True).ImagePositionPatient[2]) for p in ct["path"]
            )
        )
        r = rtstruct_reader.inspect_rtstruct(
            root / rt.iloc[0]["path"],
            ct.iloc[0]["SeriesInstanceUID"],
            ct.iloc[0]["FrameOfReferenceUID"],
            set(ct["SOPInstanceUID"]),
            ct_z,
        )
        rows.append(dict(PatientID=pid, n_ct_slices=len(ct_z), **r))
    return pd.DataFrame(rows)


def hidden_inventory(cfg: Config) -> pd.DataFrame:
    """Read-only inventory of BOTH hidden-test releases, one row per patient folder (union of the two releases).

    NIfTI release (``cfg.hidden_dir``): has_ct, sha256_file, sha256_array (raw on-disk dtype, as first recorded),
    shape, dtype, zooms, qform/sform codes, HU range. ``.npy`` release (``cfg.hidden_npy_dir``): npy_has_ct,
    npy_has_pixdim, npy_sha256_file (ct.npy), npy_pixdim_sha256_file, npy_sha256_array_int16, npy_dtype,
    npy_order (F/C), npy_shape, npy_pixdim, npy_integer_valued. Nothing is ever written into either release."""
    import nibabel as nib

    rows = []
    for pid in preprocessing.hidden_patients(cfg):
        p, q = cfg.path("hidden_dir") / pid, cfg.path("hidden_npy_dir") / pid
        ctf = p / cfg.hidden_ct_name
        r: dict[str, Any] = dict(
            patient=pid,
            has_ct=ctf.exists(),
            files="|".join(sorted(x.name for x in p.iterdir() if not x.name.startswith("."))) if p.exists() else "",
        )
        if ctf.exists():
            img = nib.load(str(ctf))
            a = np.asanyarray(img.dataobj)
            h = img.header
            r.update(
                sha256_file=utils.sha256_file(ctf),
                sha256_array=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                shape=str(a.shape),
                dtype=str(a.dtype),
                zooms=str(tuple(float(z) for z in h.get_zooms())),
                qform_code=int(h["qform_code"]),
                sform_code=int(h["sform_code"]),
                hu_min=float(a.min()),
                hu_max=float(a.max()),
                finite=bool(np.isfinite(a).all()),
            )
        nct, npx = q / cfg.hidden_npy_ct, q / cfg.hidden_npy_pixdim
        r.update(
            npy_has_ct=nct.exists(),
            npy_has_pixdim=npx.exists(),
            npy_files="|".join(sorted(x.name for x in q.iterdir() if not x.name.startswith("."))) if q.exists() else "",
        )
        if npx.exists():
            r.update(
                npy_pixdim=str(tuple(float(v) for v in np.load(npx))), npy_pixdim_sha256_file=utils.sha256_file(npx)
            )
        if nct.exists():
            b = np.load(nct, mmap_mode="r")
            integer = bool(np.isfinite(b).all() and np.array_equal(b, np.round(b)))
            r.update(
                npy_sha256_file=utils.sha256_file(nct),
                npy_dtype=str(b.dtype),
                npy_order="F" if (b.flags.f_contiguous and not b.flags.c_contiguous) else "C",
                npy_shape=str(b.shape),
                npy_integer_valued=integer,
                npy_sha256_array_int16=utils.array_sha256(b) if integer else "",
            )
        rows.append(r)
    return pd.DataFrame(rows)


def _identity_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    """Voxel differences of two arrays compared index by index (no transform): max/mean |Δ|, number of differing
    voxels, and whether every slice k along axis 2 matches slice k (slice order). NaN/None if the shapes differ."""
    if a.shape != b.shape:
        return dict(
            max_abs_diff_identity=float("nan"),
            mean_abs_diff_identity=float("nan"),
            n_diff_identity=None,
            slice_order_same=None,
        )
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return dict(
        max_abs_diff_identity=float(d.max()),
        mean_abs_diff_identity=float(d.mean()),
        n_diff_identity=int((d > 0).sum()),
        slice_order_same=bool((d.reshape(-1, d.shape[2]) == 0).all()),
    )


def hu_clipping_signature(arr: np.ndarray, lo: float = -1024.0, hi: float = 1000.0) -> dict[str, Any]:
    """Evidence of intensity clipping: voxel counts AT each limit versus the next value inside, min/max and the
    fraction outside the limits. A spike at the limit (count ≫ neighbour) with nothing beyond it indicates clipping.

    Parameters: arr — CT array (HU, any shape); lo, hi — candidate limits (HU). Returns a flat dict."""
    a = np.asarray(arr)
    n = lambda v: int((a == v).sum())  # noqa: E731
    return dict(
        min=float(a.min()),
        max=float(a.max()),
        n_at_hi=n(hi),
        n_hi_minus_1=n(hi - 1),
        n_at_lo=n(lo),
        n_lo_plus_1=n(lo + 1),
        frac_above_hi=float((a > hi).mean()),
        frac_below_lo=float((a < lo).mean()),
        spike_ratio_hi=n(hi) / max(n(hi - 1), 1),
        spike_ratio_lo=n(lo) / max(n(lo + 1), 1),
    )


def _slice_hash(s: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(s.astype(np.int16)).tobytes(), digest_size=12).digest()


def _dihedral(s: np.ndarray):
    """The 8 in-plane rotations/reflections of a 2-D slice."""
    for t in range(8):
        r = np.rot90(s, t % 4)
        yield t, (r.T if t >= 4 else r)


def exact_duplicate_search(
    hidden: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    clip: tuple[float, float] = (-1024.0, 1000.0),
    min_tissue_frac: float = 0.05,
    tissue_hu: float = -900.0,
) -> dict[str, Any]:
    """Patient-independence check: does any hidden axial slice (axis 2), under any of the 8 in-plane rotations or
    reflections, occur bit-identically among all slices (along every axis) of the reference volumes, after clipping
    both to ``clip``? Air-only slices (< ``min_tissue_frac`` voxels above ``tissue_hu``) are skipped because they
    collide trivially. A positive control (a reflected and rotated reference slice) must be found, otherwise the
    search is reported as invalid.

    A negative result excludes bit-identical scans only; it cannot exclude the same patient scanned again.
    Returns dict(n_reference_slices, n_hidden_variants, hits={patient: [(slice, transform, matches)]},
    positive_control_found)."""

    def informative(s):
        return (s > tissue_hu).mean() > min_tissue_frac

    table: dict[bytes, list[tuple[str, int, int]]] = {}
    first = None
    for pid, vol in reference.items():
        v = np.clip(np.asarray(vol), *clip)
        for ax in range(3):
            for k in range(v.shape[ax]):
                s = np.take(v, k, axis=ax)
                if informative(s):
                    table.setdefault(_slice_hash(s), []).append((pid, ax, k))
                    if first is None and ax == 2:
                        first = np.flipud(s).T
    hits, n_var = {}, 0
    for pid, vol in hidden.items():
        a = np.clip(np.asarray(vol), *clip)
        found = []
        for k in range(a.shape[2]):
            if not informative(a[:, :, k]):
                continue
            for t, s in _dihedral(a[:, :, k]):
                n_var += 1
                h = _slice_hash(s)
                if h in table:
                    found.append((k, t, table[h][:3]))
        hits[pid] = found
    control = first is not None and any(_slice_hash(s) in table for _, s in _dihedral(first))
    return dict(n_reference_slices=len(table), n_hidden_variants=n_var, hits=hits, positive_control_found=control)


def compare_hidden_releases(
    npy_arr: np.ndarray, nii_arr: np.ndarray, pixdim: Sequence[float], zooms: Sequence[float], atol_mm: float = 1e-6
) -> dict[str, Any]:
    """Release comparison: is the delivered ``ct.npy`` voxel-identical to the NIfTI array, and under which index
    transform? Tests all 48 = 3! permutations × 2³ flips T and reports every T with ``array_equal(T(npy), nii)``.
    Voxel correspondence is proven iff identity is the ONLY match; ``pixdim`` must equal the NIfTI zooms
    (element-wise, array-axis order). Shapes: both 3-D arrays (any dtype); spacings in mm."""
    import itertools

    names, n_shape_ok = [], 0
    for perm in itertools.permutations(range(3)):
        t = np.transpose(npy_arr, perm)
        if t.shape != nii_arr.shape:
            continue
        for flips in itertools.product((False, True), repeat=3):
            n_shape_ok += 1
            u = t[tuple(slice(None, None, -1) if f else slice(None) for f in flips)]
            if np.array_equal(u, nii_arr):
                names.append(f"perm={perm} flips={''.join('F' if f else '-' for f in flips)}")
    identity = "perm=(0, 1, 2) flips=---"
    pd_ = np.asarray(pixdim, float)[:3]
    z = np.asarray(zooms, float)[:3]
    return dict(
        n_transforms=48,
        n_shape_compatible=n_shape_ok,
        matches=names,
        identity_equal=identity in names,
        only_identity=names == [identity],
        **_identity_diff(npy_arr, nii_arr),
        pixdim_equal=bool(np.allclose(pd_, z, atol=atol_mm, rtol=0)),
        pixdim_max_abs_diff_mm=float(np.abs(pd_ - z).max()),
    )


# ------------------------------------------------------------------ reconstruction QC
def read_dicom_case(cfg: Config, pid: str, dindex: pd.DataFrame):
    """One patient from DICOM with the current modules (nothing written): (CTVolume, {Lung_L, Lung_R} masks on the CT
    grid, rasterisation QC dict). Shared by reconstruction and by the cache-verification check."""
    root = Path(cfg.root)
    di = dindex[dindex.PatientID == pid]
    ct = dicom_reader.load_ct_series([root / p for p in di[di.Modality == "CT"]["path"]])
    masks, qc = rtstruct_reader.rasterise_lungs(
        root / di[di.Modality == "RTSTRUCT"].iloc[0]["path"], ct.affine, ct.image_hu.shape, float(ct.spacing[2])
    )
    return ct, masks, qc


def reconstruct_case(cfg: Config, pid: str, dindex: pd.DataFrame) -> dict[str, Any]:
    """DICOM → processed-case cache + one QC row (CT-reconstruction and mask-rasterisation checks)."""
    ct, masks, qc = read_dicom_case(cfg, pid, dindex)
    dicom_reader.save_case(cfg, pid, ct, masks)
    lung = ((masks["Lung_L"] > 0) | (masks["Lung_R"] > 0)).astype(np.uint8)
    hu = ct.image_hu
    vox_l = geometry.voxel_volume_mm3(ct.affine) / 1e6
    cen = {roi: geometry.apply_affine(ct.affine, np.argwhere(masks[roi] > 0).mean(0)[None])[0] for roi in masks}
    body = preprocessing.body_mask(hu, cfg.body_threshold_hu, cfg.body_opening_iter)
    outside = (~body) & (hu >= -1024)
    _, ncomp = ndi.label(lung, structure=np.ones((3, 3, 3), bool))
    lung_hu = hu[lung > 0]
    row = dict(
        PatientID=pid,
        site=pid.split("-")[2],
        shape=str(hu.shape),
        axis_codes="".join(geometry.lps_codes_from_affine(ct.affine)),
        spacing_mm=str(tuple(np.round(ct.spacing, 4))),
        **{f"ct_{k}": v for k, v in ct.checks.items()},
        lungL_x_mm=float(cen["Lung_L"][0]),
        lungR_x_mm=float(cen["Lung_R"][0]),
        lung_volume_L=float(lung.sum() * vox_l),
        lung_mean_hu=float(lung_hu.mean()),
        lung_frac_above_m300=float((lung_hu > -300).mean()),
        lung_components_26=int(ncomp),
        air_median_hu=float(np.median(hu[outside])) if outside.any() else np.nan,
        frac_below_m1024=float((hu < -1024).mean()),
    )
    for roi, q in qc.items():
        for k, v in q.items():
            row[f"{roi}_{k}"] = json.dumps(v) if isinstance(v, dict) else v
    return row


# ------------------------------------------------------------------ orientation landmarks
def rough_lungs(ct_hu: np.ndarray, body: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Input-only rough lung mask for landmarks (air < −400 HU inside the filled body, components > 50 mL)."""
    air = (ct_hu < -400) & body
    lab, n = ndi.label(air)
    if n == 0:
        return air
    sizes = np.bincount(lab.ravel()) * float(np.prod(spacing)) / 1000.0
    sizes[0] = 0
    return np.isin(lab, np.where(sizes > 50)[0])


def landmark_orientation(ct_hu: np.ndarray, spacing: Sequence[float], ds: int = 2) -> dict[str, Any]:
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
    lr_ax = int(np.argmax(ext))
    ap_ax = 1 - lr_ax
    bone = (ct > 250) & body
    ap_offset_mm = float((np.argwhere(bone)[:, ap_ax].mean() - np.argwhere(body)[:, ap_ax].mean()) * sp[ap_ax])
    ap_code = "P" if ap_offset_mm > 0 else "A"
    lungs = rough_lungs(ct, body, sp)
    pts = np.argwhere(lungs)
    lr_c = pts[:, lr_ax]
    lr_lung_offset_mm = float((lr_c.mean() - 0.5 * (lr_c.min() + lr_c.max())) * sp[lr_ax])
    ctT, luT = (ct, lungs) if lr_ax == 0 else (ct.transpose(1, 0, 2), lungs.transpose(1, 0, 2))
    z = np.where(luT.any((0, 1)))[0]
    z0, H = z.min(), z.max() - z.min()
    offs: list[float] = []
    for k in range(z0 + int(0.2 * H), z0 + int(0.8 * H)):
        Lk = luT[:, :, k]
        if Lk.sum() < 20:
            continue
        cols = np.where(Lk.any(1))[0]
        cen = (cols.min() + cols.max()) / 2
        for j in range(Lk.shape[1]):
            r = np.where(Lk[:, j])[0]
            if len(r) < 2:
                continue
            g = np.diff(r)
            a = int(g.argmax())
            if g[a] < 3:
                continue
            seg = ctT[r[a] + 1 : r[a + 1], j, k]
            idx = np.arange(r[a] + 1, r[a + 1])[(seg > -200) & (seg < 200)]
            offs.extend((idx - cen) * sp[lr_ax])
    heart_offset_mm = float(np.mean(offs)) if offs else float("nan")
    lr_code = "L" if heart_offset_mm > 0 else "R"
    zz = pts[:, 2]
    zrel = float((zz.mean() - zz.min()) / max(zz.max() - zz.min(), 1))
    codes = [None, None, "S" if zrel < 0.5 else "I"]
    codes[lr_ax] = lr_code
    codes[ap_ax] = ap_code
    return dict(
        codes="".join(codes),
        lr_axis=lr_ax,
        body_extent_mm=ext,
        ap_bone_offset_mm=ap_offset_mm,
        heart_offset_mm=heart_offset_mm,
        lr_lung_offset_mm=lr_lung_offset_mm,
        lr_lungsize_code="L" if lr_lung_offset_mm < 0 else "R",
        si_centroid_rel=zrel,
        rough_lung_L=float(lungs.sum() * np.prod(sp) / 1e6),
    )


RULES = {0: "LR sign (heart left) [primary]", 1: "AP sign (bone posterior)", 2: "SI sign (lung centroid toward base)"}


def landmark_rule_accuracy(lm: pd.DataFrame) -> dict[str, tuple[int, int]]:
    """Per-rule (correct, total) on LCTSC cases with known DICOM codes (columns codes, true_codes, lr_axis...)."""

    def grp(codes, g):
        return [c for c in codes if AXIS_GROUP[c] == g][0]

    ok = {
        "LR/AP axis (body width)": lm.apply(
            lambda r: r["lr_axis"] == [i for i, c in enumerate(r["true_codes"]) if c in "LR"][0], axis=1
        ),
        RULES[1]: lm.apply(lambda r: grp(r["codes"], 1) == grp(r["true_codes"], 1), axis=1),
        RULES[0]: lm.apply(lambda r: grp(r["codes"], 0) == grp(r["true_codes"], 0), axis=1),
        "LR sign (right lung larger) [auxiliary]": lm.apply(
            lambda r: r["lr_lungsize_code"] == grp(r["true_codes"], 0), axis=1
        ),
        RULES[2]: lm.apply(lambda r: grp(r["codes"], 2) == grp(r["true_codes"], 2), axis=1),
    }
    return {k: (int(v.sum()), len(v)) for k, v in ok.items()}


def _check_binom(n: int, p: float) -> None:
    if not (isinstance(n, (int, np.integer)) and n >= 1):
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"error rate must lie in [0, 1], got {p!r}")


def binom_tail(n: int, k: int, p: float) -> float:
    """P(X ≥ k), X ~ Binomial(n, p). Exact sum; k ≤ 0 → 1, k > n → 0."""
    _check_binom(n, p)
    k = int(k)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return float(sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def majority_error_prob(n: int, p: float) -> dict[str, float]:
    """Error probability of a majority vote of n independent rules, each wrong with probability p.

    The majority is WRONG when more than half the votes are wrong: X ≥ ⌊n/2⌋ + 1 (n = 10 → X ≥ 6). For even n a TIE
    (X = n/2) leaves the axis undecided; it is reported separately, never counted as correct. Returns
    {threshold, p_wrong, p_tie, p_wrong_or_tie}. This is the a-priori reliability of the vote, before seeing it."""
    _check_binom(n, p)
    thr = n // 2 + 1
    p_tie = float(math.comb(n, n // 2) * p ** (n // 2) * (1 - p) ** (n // 2)) if n % 2 == 0 else 0.0
    pw = binom_tail(n, thr, p)
    return dict(threshold=thr, p_wrong=pw, p_tie=p_tie, p_wrong_or_tie=pw + p_tie)


def posterior_majority_wrong(n: int, k: int, p: float) -> float:
    """P(majority wrong | k of n votes for it), two candidate directions with equal prior, independent votes:
    p^k (1−p)^(n−k) / [p^k (1−p)^(n−k) + (1−p)^k p^(n−k)]. Uses the observed margin; model-based, not proof."""
    _check_binom(n, p)
    if not (0 <= k <= n):
        raise ValueError("k must lie in [0, n]")
    a = p**k * (1 - p) ** (n - k)
    b = (1 - p) ** k * p ** (n - k)
    return float(a / (a + b)) if a + b > 0 else float("nan")


def error_rate_upper_bound(errors: int, total: int, conf: float = 0.95) -> float:
    """One-sided Clopper–Pearson upper confidence bound for a binomial error rate (exact; errors = total → 1)."""
    from scipy import stats

    if not (0 <= errors <= total and total >= 1):
        raise ValueError("need 0 ≤ errors ≤ total, total ≥ 1")
    return 1.0 if errors == total else float(stats.beta.ppf(conf, errors + 1, total - errors))


def hidden_consensus(
    hid: pd.DataFrame, acc: dict[str, tuple[int, int]], conf: float = 0.95
) -> tuple[tuple[str, str, str], dict[str, Any]]:
    """Per-axis majority over hidden cases and its reliability under an independent-Bernoulli error model.

    For the rule deciding each axis: point error rate p̂ = errors/total on LCTSC (never below 1/(2·total)) and its
    one-sided Clopper–Pearson upper bound p_u. Reported per axis: votes; P(majority wrong) = P(X ≥ ⌊n/2⌋+1) and
    P(tie) at p̂ and at p_u (the gate uses p_u: conservative); the posterior given the observed split; and the
    one-sided tail P(X ≥ k) of the observed split (what an earlier version mislabelled as 'P(majority wrong)').
    Assumptions: independent errors across cases (violated if a scanner/site or pathology effect, e.g. a hilar mass
    mistaken for heart, affects several cases), LCTSC error rates transfer to NSCLC-Radiomics."""
    n = len(hid)
    consensus, out = [], {}
    for ax in range(3):
        top = hid["codes"].str[ax].value_counts()
        code, k = top.index[0], int(top.iloc[0])
        if len(top) > 1 and int(top.iloc[1]) == k:
            raise ValueError(f"axis {ax}: tie between {top.index[0]} and {top.index[1]} — orientation undecided")
        consensus.append(code)
        ok_, tot = acc[RULES[AXIS_GROUP[code]]]
        p_hat = max(1 - ok_ / tot, 1 / (2 * tot))
        p_u = error_rate_upper_bound(tot - ok_, tot, conf)
        m_hat, m_u = majority_error_prob(n, p_hat), majority_error_prob(n, p_u)
        out[f"axis{ax}={code}"] = dict(
            votes=f"{k}/{n}",
            dissent=hid.loc[hid["codes"].str[ax] != code, "patient"].tolist(),
            rule_errors=f"{tot - ok_}/{tot}",
            p_hat=round(p_hat, 4),
            p_ucb=round(p_u, 4),
            conf=conf,
            p_majority_wrong_hat=m_hat["p_wrong"],
            p_tie_hat=m_hat["p_tie"],
            p_majority_wrong_ucb=m_u["p_wrong"],
            p_tie_ucb=m_u["p_tie"],
            p_majority_wrong=m_u["p_wrong"],
            posterior_wrong_given_split_ucb=posterior_majority_wrong(n, k, p_u),
            observed_split_tail_ucb=binom_tail(n, k, p_u),
        )
    return tuple(consensus), out


def verify_cached_case(cfg: Config, pid: str, dindex: pd.DataFrame) -> dict[str, Any]:
    """Rebuild one case from DICOM with the CURRENT modules (nothing written) and compare with the processed-case
    cache: proves that cached reconstruction rows were produced by code identical in effect to the current package."""
    ct, masks, _ = read_dicom_case(cfg, pid, dindex)
    z = dicom_reader.read_case_file(cfg, pid)
    return dict(
        PatientID=pid,
        hu_max_abs_diff=float(np.abs(np.round(ct.image_hu) - z["image_hu"].astype(np.float32)).max()),
        lung_left_equal=bool(np.array_equal(masks["Lung_L"], z["lung_left"])),
        lung_right_equal=bool(np.array_equal(masks["Lung_R"], z["lung_right"])),
        affine_max_abs_diff=float(np.abs(ct.affine - z["affine"]).max()),
    )
