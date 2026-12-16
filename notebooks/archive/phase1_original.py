# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 3D U-Net lung segmentation in chest CT — LCTSC → hidden NSCLC-Radiomics test
#
# *Artificial Intelligence for Experimental and Applied Physics*, University of Pavia (lab: I. Postuma).
#
# This single notebook goes from raw DICOM to the submitted `lung_mask.npy` files. Every major section opens with
# **WHAT / WHY / HOW** and every claim is backed by a gate CSV in `results/gates/`, a decision-log row in
# `results/decision_log.csv` or a figure in `figures/`.
#
# **Source attribution.** "Lab L08" etc. refer to the course lab lectures (`docs/course/`); external literature is cited
# by author (Çiçek et al. 2016; Taha & Hanbury 2015; Guo et al. 2017). The assignment text is `docs/assignment.txt`.
#
# **Clinical disclaimer.** A high Dice on this dataset is *not* clinical validation.

# %% [markdown]
# ## 1 Overview
#
# **WHAT.** Train a residual 3D U-Net from random initialisation to segment the union `Lung_L ∪ Lung_R` on LCTSC
# (60 patients, 3 sites), then produce binary masks on the *exact delivered grid* of the 10 hidden-test CTs
# (`LUNG1-001…010`, NSCLC-Radiomics IDs → domain shift).
#
# **WHY.** The assignment scores mean per-patient 3D Dice on the delivered grid; any geometric error
# (flip, permutation, off-by-one crop restore) destroys the score even with a perfect network.
# Therefore geometry is verified *before* learning.
#
# **HOW.** Phases with quality gates (G0–G8). A gate is a cell that writes `results/gates/gate_<Gx>_<scope>.csv`;
# a critical FAIL raises. `MODE="smoke"` runs the same check code on 5 training patients; only `full` scope passes a gate.
#
# | Phase | Sections | Gate |
# |---|---|---|
# | 1 Discovery | 1–3 | G0 |
# | 2 Reconstruction | 4–5 | G1, G2 |
# | 3 Geometry QC | 6–7 | G2 👤, G3 👤 |
# | 4 Preprocessing, split | 8–11 | G4, G5 👤 |
# | 5 Model | 12–14 | G6 👤 |
# | 6 Training & selection | 15–21 | G7 👤 |
# | 7 Inference & submission | 22–28 | G8 👤 |

# %% [markdown]
# ## 2 Imports, CONFIG, environment, MPS smoke test
#
# **WHAT.** Process configuration, parameters, bookkeeping helpers (gates, decision log, run status), environment record,
# and an operator smoke test on Apple MPS.
#
# **WHY.** `PYTORCH_ENABLE_MPS_FALLBACK=0` must be set *before* torch is imported, otherwise an unsupported operator
# would silently run on the CPU. A silent fallback changes speed (and occasionally numerics) without any trace.
#
# **HOW.** The first code cell *assigns* the variable and asserts that torch is not yet imported (restart the kernel
# otherwise). The smoke test runs every operator the model, loss and optimiser need, forward and backward, on MPS and
# on CPU, and compares outputs (`results/device_smoke_test.csv`).

# %%
import os
import sys

if "torch" in sys.modules:
    raise RuntimeError("torch is already imported in this kernel: restart the kernel so that "
                       "PYTORCH_ENABLE_MPS_FALLBACK=0 takes effect before torch is loaded.")
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"   # assign, never setdefault (CLAUDE.md §2.1)

# %% tags=["parameters"]
# papermill / nbconvert parameters (environment variables allow running the paired .py as a script)
MODE = os.environ.get("LUNG_MODE", "full")            # "smoke" | "full"
PHASE_LIMIT = int(os.environ.get("LUNG_PHASE_LIMIT", "7"))
RUN_ID = os.environ.get("LUNG_RUN_ID", "")
TRAIN_HOURS = float(os.environ.get("LUNG_TRAIN_HOURS", "0"))   # 0 → use CONFIG default derived from the approved budget

# %%
import csv
import hashlib
import json
import math
import platform
import random
import subprocess
import time
import traceback
import warnings
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
import skimage
from skimage.draw import polygon as sk_polygon
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pydicom
from pydicom.pixels import apply_modality_lut
import nibabel as nib
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("LUNG_ROOT", Path.cwd())).resolve()
assert (ROOT / "docs" / "assignment.txt").exists(), f"run from the repository root (ROOT={ROOT})"

CONFIG: Dict[str, Any] = {
    "MODE": MODE,
    "PHASE_LIMIT": PHASE_LIMIT,
    "SEED": 20261216,                                   # fixed seed (date of the split)
    # --- paths ---
    "DATA_ROOT": "dataset",                             # approved by the student (data not moved)
    "LCTSC_DIR": "dataset/lctsc",
    "META_CSV": "dataset/metadata/metadata.csv",
    "HIDDEN_DIR": "dataset/hidden_test_nifti",          # official hidden test release used (NIfTI variant)
    "HIDDEN_CT_NAME": "CT.nii.gz",
    "MASK_NAME": "lung_mask.npy",
    # --- smoke subset: 2×S1, 2×S2, 1×S3 training patients ---
    "SMOKE_PATIENTS": ["LCTSC-Train-S1-001", "LCTSC-Train-S1-002", "LCTSC-Train-S2-001",
                       "LCTSC-Train-S2-002", "LCTSC-Train-S3-001"],
    # --- geometry tolerances ---
    "TOL_CONTOUR_PLANE_MM": 0.10,       # contour z must lie on a CT slice plane (provisional)
    "TOL_SLICE_REGULARITY_MM": 0.01,    # max |δk − median δ| (provisional)
    "TOL_HU_ONCE": 0.5,                 # max |Δ| HU vs pydicom modality LUT
    "LUNG_VOLUME_L": (1.5, 8.0),        # plausible lung-union volume (provisional, WARN only)
    "LUNG_MEAN_HU": (-900, -650),       # plausible mean lung HU (provisional, WARN only)
    # --- preprocessing (provisional until G4/G6, frozen at G7) ---
    "HU_CLIP": (-1024.0, 1000.0),       # same clip as the hidden release (min −1024, max +1000 observed)
    "WINDOW": (-1000.0, 400.0),         # L10 viewer window; [−1000, 300] is the L10 training-notebook alternative
    "BODY_THRESHOLD_HU": -500.0,        # body = tissue denser than −500 HU (input-only)
    "CROP_MARGIN_MM": 10.0,
    "TARGET_SPACING": (2.0, 2.0, 3.0),  # mm, canonical array-axis order
    "PAD_MULTIPLE": 16,
}
DATA_ROOT = ROOT / CONFIG["DATA_ROOT"]
LCTSC_DIR = ROOT / CONFIG["LCTSC_DIR"]
HIDDEN_DIR = ROOT / CONFIG["HIDDEN_DIR"]
RESULTS = ROOT / "results"
GATES = RESULTS / "gates"
FIGS = ROOT / "figures"
WORK = ROOT / "work"
CASES = WORK / "cases"
for d in (RESULTS, GATES, FIGS, WORK, CASES, RESULTS / "run_status", WORK / "checkpoints", WORK / "runs"):
    d.mkdir(parents=True, exist_ok=True)
if not RUN_ID:
    RUN_ID = time.strftime("%Y%m%d-%H%M%S") + f"_{MODE}_p{PHASE_LIMIT}"
TODAY = time.strftime("%Y-%m-%d")
print("ROOT", ROOT, "| RUN_ID", RUN_ID)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch. MPS kernels are not bit-deterministic: seeding gives
    reproducible sampling, not bit-identical training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


seed_everything(CONFIG["SEED"])

# %% [markdown]
# ### 2.0 Bookkeeping: run status, gates, decision log, experiment register
#
# * `Section` records every section as `EXECUTED`, `SKIPPED` (+ reason) or `FAILED` (+ error) in
#   `results/run_status/<run_id>.csv`. A section of a phase above `PHASE_LIMIT`, or whose prerequisite gate has not
#   passed in **full** scope, is skipped — never bypassed.
# * `Gate` writes `check, critical, status, measured_value, criterion, detail`. `SKIPPED`/`NOT_RUN` never count as PASS.
# * The decision log is append-only: changing a decision marks the old row `superseded`.

# %%
_RUN_ROWS: List[Dict[str, Any]] = []


class GateFailure(RuntimeError):
    pass


def gate_passed(gid: str) -> bool:
    """A gate is passed only in full scope with all critical checks PASS."""
    f = GATES / f"gate_{gid}_full.csv"
    if not f.exists():
        return False
    df = pd.read_csv(f)
    crit = df[df["critical"].astype(bool)]
    return bool(len(df)) and bool((crit["status"] == "PASS").all())


def approved(key: str) -> bool:
    """True if the decision log contains a frozen user-approval row with decision_id == key."""
    f = RESULTS / "decision_log.csv"
    if not f.exists():
        return False
    df = pd.read_csv(f)
    return bool(((df["decision_id"] == key) & (df["status"] == "frozen")).any())


class Section:
    """Context manager recording run status. Use as `with Section(...) as S: if S.active: ...`."""

    def __init__(self, sid: str, title: str, phase: int, requires: Sequence[str] = (), approvals: Sequence[str] = ()):
        self.sid, self.title, self.phase = sid, title, phase
        self.requires, self.approvals = list(requires), list(approvals)
        self.reason = ""
        if phase > PHASE_LIMIT:
            self.reason = f"phase {phase} > PHASE_LIMIT {PHASE_LIMIT}"
        else:
            missing = [g for g in self.requires if not gate_passed(g)]
            missing += [a for a in self.approvals if not approved(a)]
            if missing:
                self.reason = "prerequisite not passed in full scope / not approved: " + ", ".join(missing)
        self.active = self.reason == ""

    def __enter__(self):
        self.t0 = time.time()
        print(f"\n=== §{self.sid} {self.title} — {'RUN' if self.active else 'SKIPPED: ' + self.reason}")
        return self

    def __exit__(self, et, ev, tb):
        status = "EXECUTED" if self.active else "SKIPPED"
        detail = "" if self.active else self.reason
        if et is not None:
            status, detail = "FAILED", f"{et.__name__}: {ev}"
        _RUN_ROWS.append(dict(section=self.sid, title=self.title, phase=self.phase, status=status,
                              detail=detail, duration_s=round(time.time() - self.t0, 1)))
        pd.DataFrame(_RUN_ROWS).to_csv(RESULTS / "run_status" / f"{RUN_ID}.csv", index=False)
        return False


class Gate:
    """Collects checks and writes results/gates/gate_<gid>_<scope>.csv; raises on any critical FAIL."""

    def __init__(self, gid: str):
        self.gid, self.scope, self.rows = gid, MODE, []

    def check(self, name: str, ok: Optional[bool], measured: Any, criterion: str, critical: bool = True,
              detail: str = "", status: Optional[str] = None) -> None:
        if status is None:
            status = "PASS" if ok else ("FAIL" if critical else "WARN")
        self.rows.append(dict(check=name, critical=critical, status=status, measured_value=measured,
                              criterion=criterion, detail=detail))

    def skip(self, name: str, criterion: str, reason: str, critical: bool = True) -> None:
        self.check(name, None, "", criterion, critical, reason, status="SKIPPED")

    def write(self) -> pd.DataFrame:
        df = pd.DataFrame(self.rows)
        df.to_csv(GATES / f"gate_{self.gid}_{self.scope}.csv", index=False)
        with pd.option_context("display.max_colwidth", 80, "display.width", 200):
            print(df.to_string(index=False))
        fails = df[(df["status"] == "FAIL") & df["critical"].astype(bool)]
        if len(fails):
            raise GateFailure(f"gate {self.gid} ({self.scope}): critical FAIL in {list(fails['check'])}")
        return df


DECISION_COLS = ["decision_id", "date", "phase", "question", "alternatives_considered", "evidence",
                 "selected_decision", "scientific_justification", "status", "superseded_by"]


def log_decision(did: str, phase: int, question: str, alternatives: str, evidence: str, selected: str,
                 justification: str, status: str = "provisional") -> None:
    """Append-only decision log. Re-running with an identical decision is a no-op; a changed decision
    supersedes the previous active row (marked `superseded`, never deleted)."""
    f = RESULTS / "decision_log.csv"
    df = pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(columns=DECISION_COLS)
    base = df[df["decision_id"].str.split(".v").str[0] == did]
    active = base[base["status"] != "superseded"]
    if len(active):
        last = active.iloc[-1]
        if last["selected_decision"] == selected and last["status"] == status and last["evidence"] == evidence:
            return
        new_id = f"{did}.v{len(base) + 1}"
        df.loc[active.index, "status"] = "superseded"
        df.loc[active.index, "superseded_by"] = new_id
    else:
        new_id = did
    row = dict(decision_id=new_id, date=TODAY, phase=str(phase), question=question,
               alternatives_considered=alternatives, evidence=evidence, selected_decision=selected,
               scientific_justification=justification, status=status, superseded_by="")
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(f, index=False)


def register_experiment(eid: str, description: str, status: str, result: str = "", notes: str = "") -> None:
    """Experiment register (results/experiments.csv): every candidate appears, including 'not run'."""
    f = RESULTS / "experiments.csv"
    df = pd.read_csv(f, dtype=str).fillna("") if f.exists() else pd.DataFrame(
        columns=["experiment_id", "description", "status", "result", "notes", "date"])
    df = df[df["experiment_id"] != eid]
    df = pd.concat([df, pd.DataFrame([dict(experiment_id=eid, description=description, status=status,
                                           result=result, notes=notes, date=TODAY)])], ignore_index=True)
    df.to_csv(f, index=False)


def savefig(fig, name: str) -> Path:
    p = FIGS / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# %%
with Section("2.1", "Environment record and MPS operator smoke test", phase=1) as S:
    if S.active:
        def _git(*a):
            try:
                return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            except Exception:
                return ""
        env = {
            "macos": platform.mac_ver()[0], "machine": platform.machine(),
            "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                   text=True).stdout.strip(),
            "python": sys.version.split()[0], "torch": torch.__version__,
            "mps_built": torch.backends.mps.is_built(), "mps_available": torch.backends.mps.is_available(),
            "mps_recommended_max_memory_GB": round(torch.mps.recommended_max_memory() / 1e9, 2)
            if torch.backends.mps.is_available() else None,
            "PYTORCH_ENABLE_MPS_FALLBACK": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
            "PYTORCH_MPS_HIGH_WATERMARK_RATIO": os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "unset"),
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "scikit-image": skimage.__version__, "matplotlib": matplotlib.__version__,
            "pydicom": pydicom.__version__, "nibabel": nib.__version__, "SimpleITK": sitk.Version_VersionString(),
            "git_commit": _git("rev-parse", "HEAD"),
        }
        (RESULTS / "environment.json").write_text(json.dumps(env, indent=2))
        print(json.dumps(env, indent=2))
        assert env["mps_available"], "MPS not available: this project targets Apple MPS"
        DEVICE = torch.device("mps")

        def _op_tests():
            g = torch.Generator().manual_seed(0)
            x = torch.randn(1, 4, 12, 12, 8, generator=g)
            conv = nn.Conv3d(4, 6, 3, padding=1); conv_s2 = nn.Conv3d(4, 6, 3, stride=2, padding=1)
            convT = nn.ConvTranspose3d(4, 3, 2, stride=2); inorm = nn.InstanceNorm3d(4, affine=True)
            one = nn.Conv3d(4, 1, 1)
            return {
                "conv3d_k3": (conv, lambda m, t: m(t)),
                "conv3d_k3_stride2": (conv_s2, lambda m, t: m(t)),
                "conv_transpose3d_k2s2": (convT, lambda m, t: m(t)),
                "instance_norm3d_affine": (inorm, lambda m, t: m(t)),
                "conv3d_k1": (one, lambda m, t: m(t)),
                "leaky_relu": (None, lambda m, t: F.leaky_relu(t, 0.01)),
                "cat_channels": (None, lambda m, t: torch.cat([t, t * 2], 1)),
                "interpolate_trilinear": (None, lambda m, t: F.interpolate(t, scale_factor=2, mode="trilinear",
                                                                           align_corners=False)),
                "sigmoid": (None, lambda m, t: torch.sigmoid(t)),
                "bce_with_logits": (None, lambda m, t: F.binary_cross_entropy_with_logits(
                    t, (t > 0).float(), reduction="none")),
                "soft_dice_terms": (None, lambda m, t: (torch.sigmoid(t) * (t > 0).float()).sum((2, 3, 4))),
            }, x

        rows = []
        tests, x = _op_tests()
        for name, (mod, fn) in tests.items():
            try:
                xc = x.clone().requires_grad_(True)
                mc = mod
                yc = fn(mc, xc); yc.sum().backward()
                gc = xc.grad.clone()
                xm = x.clone().to(DEVICE).requires_grad_(True)
                mm = None if mod is None else __import__("copy").deepcopy(mod).to(DEVICE)
                ym = fn(mm, xm); ym.sum().backward(); torch.mps.synchronize()
                d_out = float((ym.detach().cpu() - yc.detach()).abs().max())
                d_grad = float((xm.grad.cpu() - gc).abs().max())
                ok = d_out < 1e-3 and d_grad < 1e-3
                rows.append(dict(op=name, status="OK" if ok else "MISMATCH", max_abs_diff_fwd=d_out,
                                 max_abs_diff_grad=d_grad, error=""))
            except Exception as e:
                rows.append(dict(op=name, status="FAILED", max_abs_diff_fwd=np.nan, max_abs_diff_grad=np.nan,
                                 error=f"{type(e).__name__}: {str(e)[:200]}"))
        # optimiser step + gradient clipping on MPS
        try:
            m = nn.Conv3d(1, 2, 3, padding=1).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-5)
            m(torch.randn(1, 1, 8, 8, 8, device=DEVICE)).sum().backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); torch.mps.synchronize()
            rows.append(dict(op="adamw_step+clip_grad_norm", status="OK", max_abs_diff_fwd=np.nan,
                             max_abs_diff_grad=np.nan, error=""))
        except Exception as e:
            rows.append(dict(op="adamw_step+clip_grad_norm", status="FAILED", max_abs_diff_fwd=np.nan,
                             max_abs_diff_grad=np.nan, error=str(e)[:200]))
        smoke = pd.DataFrame(rows)
        smoke.to_csv(RESULTS / "device_smoke_test.csv", index=False)
        print(smoke.to_string(index=False))
DEVICE = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# %% [markdown]
# ## 3 Dataset discovery & metadata (→ G0)
#
# **WHAT.** Audit the TCIA manifest, index every DICOM file by header (not by folder name), check every RTSTRUCT's
# references, and inventory the hidden test with SHA-256 hashes.
#
# **WHY.** Lab L08's pipeline starts with *metadata → pair → reconstruct*: a mis-paired RTSTRUCT, a duplicated series or
# a contour that is not on a CT slice plane cannot be fixed later. Metadata missingness is reported with its
# denominators (Lab L01). The hidden inputs must never change, so their hashes are recorded now and re-verified later.
#
# **HOW.** Files are grouped by `SeriesInstanceUID` read from the header (the CT of `LCTSC-Test-S1-101` lies directly in
# the study folder, not in a series sub-folder). For each RTSTRUCT: referenced series UID, frame of reference, referenced
# SOP instances, ROI names, contour types, and the distance of every lung-contour plane to the nearest CT slice plane.
# Verified by gate G0.

# %%
def lps_codes_from_affine(A: np.ndarray) -> Tuple[str, str, str]:
    """Anatomical direction toward which each array axis increases, in DICOM LPS terms
    (+x → 'L', −x → 'R', +y → 'P', −y → 'A', +z → 'S', −z → 'I')."""
    pos, neg = "LPS", "RAI"
    out = []
    for c in range(3):
        v = A[:3, c]
        k = int(np.argmax(np.abs(v)))
        out.append(pos[k] if v[k] > 0 else neg[k])
    return tuple(out)


def build_dicom_index(root: Path) -> pd.DataFrame:
    """One row per DICOM file with the header fields needed for pairing (pixels not read)."""
    rows = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not f.endswith(".dcm"):
                continue
            p = Path(dp) / f
            d = pydicom.dcmread(p, stop_before_pixels=True)
            r = dict(path=str(p.relative_to(ROOT)), PatientID=str(d.PatientID), Modality=str(d.Modality),
                     SeriesInstanceUID=str(d.SeriesInstanceUID), SOPInstanceUID=str(d.SOPInstanceUID),
                     StudyInstanceUID=str(d.StudyInstanceUID),
                     FrameOfReferenceUID=str(getattr(d, "FrameOfReferenceUID", "")))
            rows.append(r)
    return pd.DataFrame(rows)


with Section("3", "Dataset discovery, metadata and hidden inventory (G0)", phase=1) as S:
    if S.active:
        meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
        g0 = Gate("G0")
        npat = meta["PatientID"].nunique()
        per = meta.groupby("PatientID").agg(n_ct=("Modality", lambda s: (s == "CT").sum()),
                                            n_rt=("Modality", lambda s: (s == "RTSTRUCT").sum()),
                                            n_study=("StudyInstanceUID", "nunique"))
        ok_struct = bool(((per.n_ct == 1) & (per.n_rt == 1) & (per.n_study == 1)).all())
        if MODE == "full":
            g0.check("metadata: 60 patients, 1 CT + 1 RTSTRUCT in 1 study each", npat == 60 and ok_struct,
                     f"{npat} patients; structure ok={ok_struct}", "60 and all True")
        else:
            g0.skip("metadata: 60 patients, 1 CT + 1 RTSTRUCT in 1 study each", "60 and all True",
                    "SKIPPED (smoke): needs the full cohort")
        ndup = int(meta["SeriesInstanceUID"].duplicated().sum())
        g0.check("no duplicated series", ndup == 0, ndup, "0")
        miss = pd.DataFrame({"field": meta.columns, "missing": meta.isna().sum().values,
                             "denominator": len(meta)})
        miss = miss[miss["missing"] > 0]
        miss.to_csv(RESULTS / "metadata_missingness.csv", index=False)
        print("metadata missingness (rows):\n", miss.to_string(index=False))
        print("completion_status:", meta["completion_status"].value_counts().to_dict())
        print("RTSTRUCT manufacturers:", meta[meta.Modality == "RTSTRUCT"]["Manufacturer"].value_counts().to_dict())

        idx_path = WORK / "dicom_index.csv"
        if idx_path.exists():
            dindex = pd.read_csv(idx_path, dtype=str)
        else:
            t0 = time.time(); dindex = build_dicom_index(LCTSC_DIR); dindex.to_csv(idx_path, index=False)
            print(f"indexed {len(dindex)} DICOM files in {time.time() - t0:.0f} s")
        patients_all = sorted(meta["PatientID"].unique())
        patients = patients_all if MODE == "full" else CONFIG["SMOKE_PATIENTS"]
        present = set(dindex["SeriesInstanceUID"])
        want = meta[meta["PatientID"].isin(patients)]
        n_present = int(want["SeriesInstanceUID"].isin(present).sum())
        g0.check("DICOM present for every series", n_present == len(want), f"{n_present}/{len(want)}",
                 "all series present")

        # --- RTSTRUCT reference audit ---
        rt_rows = []
        for pid in patients:
            di = dindex[dindex.PatientID == pid]
            ct = di[di.Modality == "CT"]; rt = di[di.Modality == "RTSTRUCT"]
            assert len(rt) == 1 and ct["SeriesInstanceUID"].nunique() == 1, pid
            ds = pydicom.dcmread(ROOT / rt.iloc[0]["path"])
            rfor = ds.ReferencedFrameOfReferenceSequence[0]
            ref_series = rfor.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID
            names = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
            ct_sops = set(ct["SOPInstanceUID"])
            ref_sops, types, zs = set(), {}, []
            for rc in ds.ROIContourSequence:
                nm = names.get(int(rc.ReferencedROINumber), "?")
                for c in getattr(rc, "ContourSequence", []):
                    types[c.ContourGeometricType] = types.get(c.ContourGeometricType, 0) + 1
                    for ci in getattr(c, "ContourImageSequence", []):
                        ref_sops.add(str(ci.ReferencedSOPInstanceUID))
                    if nm.lower().replace("_", "").replace(" ", "") in ("lungl", "lungr"):
                        zs.append(float(c.ContourData[2]))
            # distance of every lung contour plane to the nearest CT slice plane (axial stacks: n = +z)
            ct_z = np.array(sorted(float(pydicom.dcmread(ROOT / p, stop_before_pixels=True).ImagePositionPatient[2])
                                   for p in ct["path"]))
            dz = np.abs(np.asarray(zs)[:, None] - ct_z[None, :]).min(1) if zs else np.array([np.inf])
            rt_rows.append(dict(PatientID=pid, rt_manufacturer=str(getattr(ds, "Manufacturer", "")),
                                roi_names="|".join(names.values()),
                                ref_series_ok=ref_series == ct.iloc[0]["SeriesInstanceUID"],
                                for_ok=str(rfor.FrameOfReferenceUID) == ct.iloc[0]["FrameOfReferenceUID"],
                                ref_sops_in_ct=f"{len(ref_sops & ct_sops)}/{len(ref_sops)}",
                                ref_sops_all_present=ref_sops <= ct_sops, contour_types=json.dumps(types),
                                lung_contour_plane_max_dist_mm=float(dz.max()), n_ct_slices=len(ct_z)))
        rt_audit = pd.DataFrame(rt_rows)
        rt_audit.to_csv(RESULTS / "rtstruct_audit.csv", index=False)
        print(rt_audit.drop(columns=["roi_names"]).to_string(index=False))
        print("S1-101 ROI names:", rt_audit.loc[rt_audit.PatientID == "LCTSC-Test-S1-101", "roi_names"].tolist())
        g0.check("RTSTRUCT references its CT series and frame of reference",
                 bool((rt_audit.ref_series_ok & rt_audit.for_ok).all()),
                 f"{int((rt_audit.ref_series_ok & rt_audit.for_ok).sum())}/{len(rt_audit)}", "all")
        g0.check("RTSTRUCT referenced SOP instances all present in CT", bool(rt_audit.ref_sops_all_present.all()),
                 f"{int(rt_audit.ref_sops_all_present.sum())}/{len(rt_audit)}", "all", critical=False)
        mx = float(rt_audit.lung_contour_plane_max_dist_mm.max())
        g0.check("lung contours lie on CT slice planes", mx <= CONFIG["TOL_CONTOUR_PLANE_MM"], f"{mx:.4f} mm",
                 f"≤ {CONFIG['TOL_CONTOUR_PLANE_MM']} mm (provisional)")
        usable = len(rt_audit)
        g0.check("usable patients (no exclusions)", usable == len(patients), f"{usable}/{len(patients)}",
                 "all usable; any exclusion needs approval", critical=False)

        # --- hidden-test inventory and hashes ---
        hid_rows = []
        for p in sorted(HIDDEN_DIR.iterdir()):
            if not p.is_dir():
                continue
            ctf = p / CONFIG["HIDDEN_CT_NAME"]
            r = dict(patient=p.name, files="|".join(sorted(x.name for x in p.iterdir() if not x.name.startswith("."))),
                     has_ct=ctf.exists())
            if ctf.exists():
                img = nib.load(str(ctf)); a = np.asanyarray(img.dataobj)
                h = img.header
                r.update(sha256_file=sha256_file(ctf), sha256_array=hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),
                         shape=str(a.shape), dtype=str(a.dtype), zooms=str(tuple(float(z) for z in h.get_zooms())),
                         qform_code=int(h["qform_code"]), sform_code=int(h["sform_code"]),
                         hu_min=float(a.min()), hu_max=float(a.max()), finite=bool(np.isfinite(a).all()))
            hid_rows.append(r)
        hidden_inv = pd.DataFrame(hid_rows)
        hidden_inv.to_csv(RESULTS / "hidden_inventory.csv", index=False)
        hash_file = RESULTS / "hidden_hashes.json"
        hashes = {r["patient"]: r.get("sha256_file") for r in hid_rows if r["has_ct"]}
        if not hash_file.exists():
            hash_file.write_text(json.dumps(hashes, indent=2))
        recorded = json.loads(hash_file.read_text())
        print(hidden_inv.drop(columns=["sha256_file", "sha256_array"]).to_string(index=False))
        missing_ct = hidden_inv.loc[~hidden_inv.has_ct, "patient"].tolist()
        g0.check("hidden inventory complete (every folder has a CT)", len(missing_ct) == 0,
                 f"{int(hidden_inv.has_ct.sum())}/{len(hidden_inv)} with CT; missing={missing_ct}",
                 "10/10", critical=False)
        g0.check("no hidden ID overlaps LCTSC", not (set(hidden_inv.patient) & set(patients_all)),
                 len(set(hidden_inv.patient) & set(patients_all)), "0")
        g0.check("SHA-256 recorded and unchanged for every hidden CT", recorded == hashes,
                 f"{len(hashes)} hashes", "identical to first inventory")
        g0.check("hidden NIfTI carries orientation codes (qform/sform)",
                 bool(((hidden_inv.qform_code > 0) | (hidden_inv.sform_code > 0)).all()),
                 f"qform={hidden_inv.qform_code.unique().tolist()} sform={hidden_inv.sform_code.unique().tolist()}",
                 "> 0", critical=False,
                 detail="codes 0 → nibabel's fallback affine; orientation must come from anatomy (G3)")
        g0.write()

# %% [markdown]
# **Interpretation (G0).** The manifest is internally consistent; the RTSTRUCT of `LCTSC-Test-S1-101` comes from
# Plastimatch rather than MIM but references the same CT series. The hidden NIfTI headers contain voxel sizes but
# *no orientation codes* (`qform_code = sform_code = 0`), so the anatomical direction of the array axes must be
# established from image content in §6 (G3). 👤 **G0 approval:** no patient is excluded.

# %% [markdown]
# ## 4 CT DICOM reconstruction (→ G1)
#
# **WHAT.** Rebuild each CT as a float32 HU volume with an explicit 4×4 *index → LPS* affine.
#
# **WHY.** Lab L01: slices are ordered by their projection on the slice normal, $t_k = \mathbf n\cdot\mathbf p_k$ with
# $\mathbf n = \mathbf u\times\mathbf v$ (row and column direction cosines from `ImageOrientationPatient`,
# $\mathbf p_k$ = `ImagePositionPatient`). File names and `InstanceNumber` are not geometry. HU = slope·SV + intercept,
# applied once per slice in float32 (the course helper casts to int16 *before* rescaling — avoided here).
#
# **HOW.** Array layout `vol[i, j, k]` with *i = column index, j = row index, k = sorted slice*. Then
# $$\mathbf x_{\text{LPS}} = \mathbf p_0 + i\,\Delta_c\,\mathbf u + j\,\Delta_r\,\mathbf v + k\,\delta\,\mathbf n,$$
# where `PixelSpacing = [Δr, Δc]` (row spacing first!). Checks (G1): regular stack, single orientation/FoR,
# HU applied once (vs `pydicom.apply_modality_lut`), affine round trip on 1000 random voxels, affine reproduces every
# slice's `ImagePositionPatient`.

# %%
@dataclass
class CTVolume:
    image_hu: np.ndarray            # float32, native layout (i=col, j=row, k=slice)
    affine: np.ndarray              # 4×4 index → LPS (mm)
    spacing: np.ndarray             # mm, array-axis order
    sop_uids: List[str]
    positions: np.ndarray           # (K, 3) ImagePositionPatient in sorted order
    checks: Dict[str, Any]


def load_ct_series(files: Sequence[Path]) -> CTVolume:
    """Reconstruct one CT series (own sorting by t_k = n·p_k, HU in float32 exactly once)."""
    dss = [pydicom.dcmread(f) for f in files]
    iops = {tuple(np.round(np.asarray(d.ImageOrientationPatient, float), 5)) for d in dss}
    fors = {str(d.FrameOfReferenceUID) for d in dss}
    series = {str(d.SeriesInstanceUID) for d in dss}
    iop = np.asarray(dss[0].ImageOrientationPatient, float)
    u, v = iop[:3], iop[3:]
    n = np.cross(u, v)
    t = np.array([float(np.dot(n, np.asarray(d.ImagePositionPatient, float))) for d in dss])
    order = np.argsort(t)
    dss = [dss[o] for o in order]; t = t[order]
    delta = np.diff(t)
    d_med = float(np.median(delta))
    dr, dc = (float(x) for x in dss[0].PixelSpacing)
    vol = np.empty((int(dss[0].Columns), int(dss[0].Rows), len(dss)), np.float32)
    for k, d in enumerate(dss):
        sv = d.pixel_array.astype(np.float32)                      # stored values (no LUT applied)
        hu = sv * float(getattr(d, "RescaleSlope", 1.0)) + float(getattr(d, "RescaleIntercept", 0.0))
        vol[:, :, k] = hu.T                                         # (row, col) → (i=col, j=row)
    # HU applied exactly once: recompute the middle slice through pydicom's modality LUT
    km = len(dss) // 2
    ref = apply_modality_lut(dss[km].pixel_array, dss[km]).astype(np.float32).T
    hu_diff = float(np.abs(ref - vol[:, :, km]).max())
    p0 = np.asarray(dss[0].ImagePositionPatient, float)
    A = np.eye(4)
    A[:3, 0] = u * dc; A[:3, 1] = v * dr; A[:3, 2] = n * d_med; A[:3, 3] = p0
    pos = np.array([np.asarray(d.ImagePositionPatient, float) for d in dss])
    pred = (A @ np.c_[np.zeros((len(dss), 2)), np.arange(len(dss)), np.ones(len(dss))].T).T[:, :3]
    rng = np.random.default_rng(0)
    ijk = np.c_[rng.uniform(0, vol.shape[0] - 1, 1000), rng.uniform(0, vol.shape[1] - 1, 1000),
                rng.uniform(0, vol.shape[2] - 1, 1000), np.ones(1000)]
    rt = (np.linalg.inv(A) @ (A @ ijk.T)).T
    checks = dict(n_slices=len(dss), slice_irregularity_mm=float(np.abs(delta - d_med).max()) if len(delta) else 0.0,
                  n_orientations=len(iops), n_for=len(fors), n_series=len(series), hu_once_max_diff=hu_diff,
                  affine_roundtrip_err_vox=float(np.abs(rt - ijk).max()),
                  affine_vs_ipp_err_mm=float(np.abs(pred - pos).max()),
                  hu_min=float(vol.min()), hu_max=float(vol.max()))
    return CTVolume(vol, A, np.array([dc, dr, d_med]), [str(d.SOPInstanceUID) for d in dss], pos, checks)


def body_mask(ct_hu: np.ndarray, threshold: float = -500.0, opening_iter: int = 2) -> np.ndarray:
    """Input-only body mask: tissue > threshold → opening (detach couch) → largest 3D component →
    per-axial-slice hole filling (lungs are inside the body). Slices along array axis 2."""
    m = ct_hu > threshold
    m = ndi.binary_opening(m, structure=np.ones((3, 3, 1), bool), iterations=opening_iter)
    lab, nlab = ndi.label(m)
    if nlab == 0:
        return m
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    m = lab == int(np.argmax(sizes))
    for k in range(m.shape[2]):
        m[:, :, k] = ndi.binary_fill_holes(m[:, :, k])
    return m

# %% [markdown]
# ## 5 RTSTRUCT interpretation & rasterisation (→ G2)
#
# **WHAT.** Convert the `Lung_L` and `Lung_R` contour polygons (mm, LPS) into voxel masks on the CT grid.
#
# **WHY.** Contour vertices are physical coordinates, *not* indices: they must go through the inverse affine. A
# polygon fill convention (which boundary voxels are "in") determines a ±0.5-voxel partial-volume ambiguity that no
# method can remove — it is part of the reference itself.
#
# **HOW.** Rule (decision D-RASTER): vertices → $A^{-1}$ → fractional (i, j, k); `skimage.draw.polygon` fills voxels whose
# *centres* lie inside the polygon; several contours of one ROI on one slice are combined with the **even–odd (XOR)**
# rule, which represents nested contours as holes; overlapping non-nested contours are detected and reported. Only
# `CLOSED_PLANAR` contours are rasterised. ROI matching: name lower-cased with `_`/spaces removed must equal `lungl` /
# `lungr` (exactly one each). Verification (G2): contour-vertex → mask-boundary distance (boundary = midpoints between
# 4-neighbour inside/outside voxel pairs), left/right check via the affine (Lung_L centroid has larger LPS-x), lung HU,
# volume and connected components.

# %%
LUNG_ALIASES = {"lungl": "Lung_L", "lungr": "Lung_R"}


def _norm_roi(name: str) -> str:
    return name.lower().replace("_", "").replace(" ", "").replace("-", "")


def rasterise_lungs(rt_path: Path, ct: CTVolume) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Rasterise Lung_L / Lung_R on the native CT grid. Returns masks and per-ROI QC values."""
    ds = pydicom.dcmread(rt_path)
    names = {int(r.ROINumber): str(r.ROIName) for r in ds.StructureSetROISequence}
    matches = {key: [num for num, nm in names.items() if _norm_roi(nm) == key] for key in LUNG_ALIASES}
    for key, nums in matches.items():
        if len(nums) != 1:
            raise ValueError(f"ROI match for {key}: {len(nums)} candidates in {list(names.values())}")
    Ainv = np.linalg.inv(ct.affine)
    shape = ct.image_hu.shape
    masks, qc = {}, {}
    for key, (num,) in matches.items():
        roi = LUNG_ALIASES[key]
        rc = [r for r in ds.ROIContourSequence if int(r.ReferencedROINumber) == num][0]
        per_slice: Dict[int, List[np.ndarray]] = {}
        types, n_out, n_vert, kerr = {}, 0, 0, 0.0
        for c in rc.ContourSequence:
            gt = str(c.ContourGeometricType)
            types[gt] = types.get(gt, 0) + 1
            if gt != "CLOSED_PLANAR":
                continue
            xyz = np.asarray(c.ContourData, float).reshape(-1, 3)
            ijk = (Ainv @ np.c_[xyz, np.ones(len(xyz))].T).T[:, :3]
            k = int(np.round(ijk[:, 2].mean()))
            kerr = max(kerr, float(np.abs(ijk[:, 2] - k).max() * ct.spacing[2]))
            n_vert += len(ijk)
            n_out += int(((ijk[:, 0] < -0.5) | (ijk[:, 0] > shape[0] - 0.5) |
                          (ijk[:, 1] < -0.5) | (ijk[:, 1] > shape[1] - 0.5)).sum())
            if 0 <= k < shape[2]:
                per_slice.setdefault(k, []).append(ijk[:, :2])
        m = np.zeros(shape, np.uint8)
        n_overlap = 0
        verts = []
        for k, polys in per_slice.items():
            acc = np.zeros(shape[:2], np.uint8)
            fills = []
            for pij in polys:
                rr, cc = sk_polygon(pij[:, 0], pij[:, 1], shape=shape[:2])   # clipped to the grid
                f = np.zeros(shape[:2], bool); f[rr, cc] = True
                fills.append(f)
                acc ^= f.astype(np.uint8)                                   # even–odd rule
                verts.append(np.c_[pij, np.full(len(pij), k)])
            if len(fills) > 1:                                              # overlapping but not nested?
                for a in range(len(fills)):
                    for b in range(a + 1, len(fills)):
                        inter = fills[a] & fills[b]
                        if inter.any() and not (inter.sum() == min(fills[a].sum(), fills[b].sum())):
                            n_overlap += 1
            m[:, :, k] = acc
        masks[roi] = m
        # vertex → boundary distance (in-plane, voxels): boundary = midpoints of inside/outside 4-neighbour pairs
        mids = []
        for ax in (0, 1):
            a = m.astype(bool)
            sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
            diff = a[tuple(sl0)] != a[tuple(sl1)]
            pts = np.argwhere(diff).astype(float)
            pts[:, ax] += 0.5
            mids.append(pts)
        mids = np.concatenate(mids)
        V = np.concatenate(verts) if verts else np.zeros((0, 3))
        if len(mids) and len(V):
            tree = cKDTree(np.c_[mids[:, :2], mids[:, 2] * 1e4])
            d, _ = tree.query(np.c_[V[:, :2], V[:, 2] * 1e4])
        else:
            d = np.array([np.inf])
        qc[roi] = dict(contour_types=types, n_slices=len(per_slice), n_vertices=n_vert,
                       frac_vertices_outside_fov=n_out / max(n_vert, 1), n_overlapping_nonnested=n_overlap,
                       vertex_boundary_median_vox=float(np.median(d)), vertex_boundary_p95_vox=float(np.percentile(d, 95)),
                       contour_plane_err_mm=kerr, voxels=int(m.sum()))
    return masks, qc


def case_path(pid: str) -> Path:
    return CASES / f"{pid}.npz"


def reconstruct_case(pid: str, dindex: pd.DataFrame) -> Dict[str, Any]:
    """DICOM → native arrays + QC values; caches work/cases/<pid>.npz (native LPS layout)."""
    di = dindex[dindex.PatientID == pid]
    ct = load_ct_series([ROOT / p for p in di[di.Modality == "CT"]["path"]])
    masks, qc = rasterise_lungs(ROOT / di[di.Modality == "RTSTRUCT"].iloc[0]["path"], ct)
    lung = ((masks["Lung_L"] > 0) | (masks["Lung_R"] > 0)).astype(np.uint8)
    hu = ct.image_hu
    codes = lps_codes_from_affine(ct.affine)
    np.savez_compressed(case_path(pid), image_hu=np.clip(np.round(hu), -32768, 32767).astype(np.int16),
                        lung_left=masks["Lung_L"], lung_right=masks["Lung_R"], lung=lung,
                        spacing=ct.spacing, affine=ct.affine, axis_codes=np.array(codes))
    # physical QC
    vox_ml = abs(np.linalg.det(ct.affine[:3, :3])) / 1000.0
    cen = {}
    for roi in ("Lung_L", "Lung_R"):
        idx = np.argwhere(masks[roi] > 0).mean(0)
        cen[roi] = (ct.affine @ np.r_[idx, 1.0])[:3]
    body = body_mask(hu)
    outside = (~body) & (hu >= -1024)
    lab26, ncomp = ndi.label(lung, structure=np.ones((3, 3, 3), bool))
    lung_hu = hu[lung > 0]
    row = dict(PatientID=pid, site=pid.split("-")[2], shape=str(hu.shape), axis_codes="".join(codes),
               spacing_mm=str(tuple(np.round(ct.spacing, 4))), **{f"ct_{k}": v for k, v in ct.checks.items()},
               lungL_x_mm=float(cen["Lung_L"][0]), lungR_x_mm=float(cen["Lung_R"][0]),
               lung_volume_L=float(lung.sum() * vox_ml / 1000.0), lung_mean_hu=float(lung_hu.mean()),
               lung_frac_above_m300=float((lung_hu > -300).mean()), lung_components_26=int(ncomp),
               air_median_hu=float(np.median(hu[outside])) if outside.any() else np.nan,
               frac_below_m1024=float((hu < -1024).mean()))
    for roi, q in qc.items():
        for k, v in q.items():
            row[f"{roi}_{k}"] = json.dumps(v) if isinstance(v, dict) else v
    return row


# %%
with Section("4-5", "CT reconstruction and RTSTRUCT rasterisation (G1, G2)", phase=2, requires=["G0"]) as S:
    if S.active:
        dindex = pd.read_csv(WORK / "dicom_index.csv", dtype=str)
        meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else CONFIG["SMOKE_PATIENTS"]
        recon_csv = RESULTS / f"reconstruction_qc_{MODE}.csv"
        old = pd.read_csv(recon_csv) if recon_csv.exists() else pd.DataFrame(columns=["PatientID"])
        rows = [r for _, r in old.iterrows() if case_path(r["PatientID"]).exists() and r["PatientID"] in patients]
        done = {r["PatientID"] for r in rows}
        rows = [dict(r) for r in rows]
        for pid in patients:
            if pid in done:
                continue
            t0 = time.time()
            rows.append(reconstruct_case(pid, dindex))
            print(f"{pid}: {time.time() - t0:.1f} s")
            pd.DataFrame(rows).to_csv(recon_csv, index=False)
        rq = pd.DataFrame(rows).sort_values("PatientID").reset_index(drop=True)
        rq.to_csv(recon_csv, index=False)

        g1 = Gate("G1")
        c = CONFIG
        g1.check("regular slice stack", bool((rq.ct_slice_irregularity_mm <= c["TOL_SLICE_REGULARITY_MM"]).all()),
                 f"max {rq.ct_slice_irregularity_mm.max():.4f} mm", f"≤ {c['TOL_SLICE_REGULARITY_MM']} mm (provisional)")
        g1.check("one orientation, frame of reference and series per CT",
                 bool(((rq.ct_n_orientations == 1) & (rq.ct_n_for == 1) & (rq.ct_n_series == 1)).all()),
                 "all 1" if ((rq.ct_n_orientations == 1) & (rq.ct_n_for == 1)).all() else "violations", "1")
        g1.check("HU applied exactly once", bool((rq.ct_hu_once_max_diff <= c["TOL_HU_ONCE"]).all()),
                 f"max |Δ| {rq.ct_hu_once_max_diff.max():.3g} HU", f"≤ {c['TOL_HU_ONCE']} HU")
        g1.check("affine round trip (1000 random voxels)", bool((rq.ct_affine_roundtrip_err_vox < 1e-6).all()),
                 f"max {rq.ct_affine_roundtrip_err_vox.max():.2e} vox", "< 1e-6 voxel")
        g1.check("affine reproduces every ImagePositionPatient", bool((rq.ct_affine_vs_ipp_err_mm < 1e-3).all()),
                 f"max {rq.ct_affine_vs_ipp_err_mm.max():.2e} mm", "< 1e-3 mm")
        air_ok = rq.air_median_hu.between(-1050, -950)
        g1.check("air outside the body ≈ −1000 HU", bool(air_ok.all()),
                 f"range [{rq.air_median_hu.min():.0f}, {rq.air_median_hu.max():.0f}] HU", "−1000 ± 50 HU",
                 critical=False, detail="outside-FOV padding (< −1024 HU) is clipped to −1024 in preprocess_ct; "
                                        f"max fraction of voxels < −1024: {rq.frac_below_m1024.max():.3f}")
        g1.write()

        g2 = Gate("G2")
        g2.check("exactly one Lung_L and one Lung_R, both non-empty",
                 bool(((rq.Lung_L_voxels > 0) & (rq.Lung_R_voxels > 0)).all()),
                 f"min voxels L={rq.Lung_L_voxels.min()} R={rq.Lung_R_voxels.min()}", "> 0 (ROI matcher raises otherwise)")
        med = rq[["Lung_L_vertex_boundary_median_vox", "Lung_R_vertex_boundary_median_vox"]].max(1)
        p95 = rq[["Lung_L_vertex_boundary_p95_vox", "Lung_R_vertex_boundary_p95_vox"]].max(1)
        g2.check("vertex→boundary median not > 1 voxel", bool((med <= 1.0).all()), f"max {med.max():.3f} vox",
                 "≤ 1 voxel (critical)")
        g2.check("vertex→boundary median ≤ 0.5 voxel (target)", bool((med <= 0.5).all()), f"max {med.max():.3f} vox",
                 "≤ 0.5 (target)", critical=False)
        g2.check("vertex→boundary p95 ≤ 1.0 voxel (target)", bool((p95 <= 1.0).all()), f"max {p95.max():.3f} vox",
                 "≤ 1.0 (target)", critical=False)
        g2.check("left/right via affine: Lung_L centroid has larger LPS-x", bool((rq.lungL_x_mm > rq.lungR_x_mm).all()),
                 f"{int((rq.lungL_x_mm > rq.lungR_x_mm).sum())}/{len(rq)}", "all")
        hu_ok = rq.lung_mean_hu.between(*c["LUNG_MEAN_HU"])
        g2.check("mean lung HU plausible", bool(hu_ok.all()),
                 f"range [{rq.lung_mean_hu.min():.0f}, {rq.lung_mean_hu.max():.0f}]; max frac>−300 HU "
                 f"{rq.lung_frac_above_m300.max():.3f}", f"{c['LUNG_MEAN_HU']} (provisional)", critical=False,
                 detail="outliers: " + ",".join(rq.PatientID[~hu_ok]))
        v_ok = rq.lung_volume_L.between(*c["LUNG_VOLUME_L"])
        g2.check("lung volume plausible (never an exclusion rule)", bool(v_ok.all()),
                 f"range [{rq.lung_volume_L.min():.2f}, {rq.lung_volume_L.max():.2f}] L", f"{c['LUNG_VOLUME_L']} L",
                 critical=False, detail="outliers: " + ",".join(rq.PatientID[~v_ok]))
        fov = rq[["Lung_L_frac_vertices_outside_fov", "Lung_R_frac_vertices_outside_fov"]].max(1)
        g2.check("contour vertices inside the CT FOV", bool((fov == 0).all()), f"max fraction {fov.max():.4f}", "0",
                 critical=False)
        ov = rq[["Lung_L_n_overlapping_nonnested", "Lung_R_n_overlapping_nonnested"]].sum(1)
        g2.check("no overlapping non-nested contours", bool((ov == 0).all()), f"total {int(ov.sum())}", "0",
                 critical=False, detail="patients: " + ",".join(rq.PatientID[ov > 0]))
        types = set()
        for col in ("Lung_L_contour_types", "Lung_R_contour_types"):
            for s in rq[col]:
                types |= set(json.loads(s))
        g2.check("only CLOSED_PLANAR lung contours", types <= {"CLOSED_PLANAR"}, ",".join(sorted(types)),
                 "CLOSED_PLANAR only", critical=False)
        g2.check("26-connected components of the lung union reported", True,
                 f"range {rq.lung_components_26.min()}–{rq.lung_components_26.max()}", "reported", critical=False)
        g2.check("rt_utils comparison", None, "", "≥5 patients", critical=False, status="NOT_RUN",
                 detail="rt-utils not installed (deadline triage); correctness rests on the physical checks above")
        g2.check("👤 QC gallery reviewed by the student", None, "", "approval", critical=False, status="NOT_RUN",
                 detail="gallery produced in §7; approval recorded in the decision log")
        g2.write()
        log_decision("D-RASTER", 2, "How are RTSTRUCT contours rasterised?",
                     "rt_utils (cv2 fill, own slice sort); union of polygons; even–odd rule",
                     f"G2 vertex→boundary median ≤ {med.max():.3f} vox, p95 ≤ {p95.max():.3f} vox; L/R check 100%",
                     "vertices → inverse affine → skimage.draw.polygon (voxel centres inside), even–odd XOR per slice, "
                     "CLOSED_PLANAR only, ROI names normalised to lungl/lungr",
                     "Physical coordinates through the affine avoid index/coordinate confusion; XOR represents holes.",
                     status="frozen")

# %% [markdown]
# **Interpretation (G1/G2).** See the printed gate tables: every CT is a regular axial stack, HU are applied once and
# the affine round trip is exact to floating-point precision. The vertex→boundary distance measures how faithfully the
# polygon fill follows the contour; a median well below 0.5 voxel means the fill convention, not a geometric error,
# dominates the residual. Volume/HU outliers are reviewed in the QC gallery, never used to exclude a patient.

# %% [markdown]
# ## 6 Image–mask geometry verification and hidden-test orientation (→ G3)
#
# **WHAT.** (a) Define one canonical array convention. (b) Establish the anatomical direction of the hidden-test array
# axes, which the NIfTI header does not encode (`qform_code = sform_code = 0`).
#
# **WHY.** The assignment requires the mask on the *delivered* grid. Our network learns anatomy in a fixed layout; if the
# hidden arrays were, say, cranio-caudally reversed relative to training, predictions would be garbage. Equal shapes
# prove nothing (demonstrated below with a flipped mask).
#
# **HOW.** Three input-only anatomical rules, each **validated on the 60 LCTSC CTs** whose orientation is known exactly
# from DICOM, then applied to every hidden CT:
# 1. *LR vs AP axis:* the chest is wider (left–right) than deep (anterior–posterior) → in-plane axis with the larger
#    body extent is LR.
# 2. *Posterior:* bone (HU > 250) inside the body is concentrated posteriorly (spine, scapulae, posterior ribs).
# 3. *Left side (primary):* the heart — soft tissue (−200…200 HU) in the mediastinal gap between the lungs at the
#    central 20–80 % of the lung height — lies to the patient's left of the lungs' midpoint.
#    (*Auxiliary, reported only:* the right lung is larger. A first attempt used this as the primary rule; it was right in
#    only 45/60 LCTSC CTs, the gate failed, and the rule was replaced — decision D-G3-ATTEMPT1.)
# 4. *Superior:* the lungs are cone-shaped with a broad base: the lung-volume centroid lies in the inferior half of the
#    lung's cranio-caudal extent.
#
# Per-case rules are statistical (error rates measured on LCTSC). The hidden release is assumed to share one
# orientation (one conversion pipeline); the per-axis majority over the 10 cases is accepted only if the binomial
# probability that it is wrong, given the LCTSC-measured error rate, is < 10⁻³.
#
# A rough input-only lung mask (air < −400 HU inside the filled body, excluding external air, components > 50 mL) is used
# by rules 3–4. The verdict is `PROVISIONAL` at best: anatomy cannot detect sub-voxel or off-by-one shifts — but our
# masks are produced *in the delivered index order*, so the only risk is a mis-identified axis direction.

# %%
AXIS_GROUP = {"L": 0, "R": 0, "P": 1, "A": 1, "S": 2, "I": 2}


def orientation_transform(src: Sequence[str], dst: Sequence[str]) -> Tuple[List[int], List[bool]]:
    """perm[d] = source axis that becomes destination axis d; flips[d] = reverse that axis."""
    perm, flips = [], []
    for d in dst:
        s = [i for i, c in enumerate(src) if AXIS_GROUP[c] == AXIS_GROUP[d]]
        assert len(s) == 1, (src, dst)
        perm.append(s[0]); flips.append(src[s[0]] != d)
    return perm, flips


def reorient(arr: np.ndarray, src: Sequence[str], dst: Sequence[str]) -> np.ndarray:
    """Explicit permutation + flips (lossless). reorient(reorient(a, s, d), d, s) == a."""
    perm, flips = orientation_transform(src, dst)
    out = np.transpose(arr, perm)
    for ax, f in enumerate(flips):
        if f:
            out = np.flip(out, ax)
    return np.ascontiguousarray(out)


def reorient_affine(A: np.ndarray, shape_src: Sequence[int], src: Sequence[str], dst: Sequence[str]) -> np.ndarray:
    """Affine of the reoriented array: new index → source index → LPS."""
    perm, flips = orientation_transform(src, dst)
    T = np.zeros((4, 4)); T[3, 3] = 1
    for d, (s, f) in enumerate(zip(perm, flips)):
        if f:
            T[s, d] = -1; T[s, 3] = shape_src[s] - 1
        else:
            T[s, d] = 1
    return A @ T


def rough_lungs(ct_hu: np.ndarray, body: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
    """Input-only rough lung mask for orientation landmarks (not used for training)."""
    air = (ct_hu < -400) & body
    lab, n = ndi.label(air)
    if n == 0:
        return air
    sizes = np.bincount(lab.ravel()) * float(np.prod(spacing)) / 1000.0  # mL
    sizes[0] = 0
    keep = np.where(sizes > 50)[0]
    return np.isin(lab, keep)


def landmark_orientation(ct_hu: np.ndarray, spacing: Sequence[float], ds: int = 2) -> Dict[str, Any]:
    """Infer anatomical axis codes (array axis 2 = slice axis) from anatomy only (input-only).
    Computed on a 2× in-plane downsampled copy for speed (landmarks are centimetre-scale); the body-mask opening is
    scaled (1 iteration instead of 2) so that its physical size matches the full-resolution mask."""
    ct = np.asarray(ct_hu[::ds, ::ds, :], np.float32)
    sp = np.asarray(spacing, float) * np.array([ds, ds, 1])
    body = body_mask(ct, opening_iter=max(1, 2 // ds))
    # rule 1: LR axis = in-plane axis with the larger physical body extent (median over slices with body)
    ext = []
    for ax in (0, 1):
        proj = body.any(axis=1 - ax)
        lens = proj.sum(0) * sp[ax]
        ext.append(float(np.median(lens[lens > 0])))
    lr_ax = int(np.argmax(ext)); ap_ax = 1 - lr_ax
    # rule 2: posterior = direction of the bone-centroid offset from the body centroid along AP
    bone = (ct > 250) & body
    ap_offset_mm = float((np.argwhere(bone)[:, ap_ax].mean() - np.argwhere(body)[:, ap_ax].mean()) * sp[ap_ax])
    ap_code = "P" if ap_offset_mm > 0 else "A"
    lungs = rough_lungs(ct, body, sp)
    pts = np.argwhere(lungs)
    lr_c = pts[:, lr_ax]
    # rule 3a (auxiliary, weak): right lung larger → lung centroid shifted toward the patient's right
    lr_lung_offset_mm = float((lr_c.mean() - 0.5 * (lr_c.min() + lr_c.max())) * sp[lr_ax])
    # rule 3b (primary): heart → mediastinal soft tissue (−200…200 HU) in the gap between the lungs, at the central
    # 20–80 % of the lung cranio-caudal extent, lies to the patient's LEFT of the lungs' left-right midpoint
    ctT, luT = (ct, lungs) if lr_ax == 0 else (ct.transpose(1, 0, 2), lungs.transpose(1, 0, 2))
    z = np.where(luT.any((0, 1)))[0]; z0, H = z.min(), z.max() - z.min()
    offs = []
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
    lr_code = "L" if heart_offset_mm > 0 else "R"      # heart at high index → axis increases toward patient left
    # rule 4: lung-volume centroid in the inferior half of the lung cranio-caudal extent (cone with broad base)
    zz = pts[:, 2]
    zrel = float((zz.mean() - zz.min()) / max(zz.max() - zz.min(), 1))
    si_code = "S" if zrel < 0.5 else "I"
    codes = [None, None, si_code]
    codes[lr_ax] = lr_code; codes[ap_ax] = ap_code
    return dict(codes="".join(codes), lr_axis=lr_ax, body_extent_mm=ext, ap_bone_offset_mm=ap_offset_mm,
                heart_offset_mm=heart_offset_mm, lr_lung_offset_mm=lr_lung_offset_mm,
                lr_lungsize_code="L" if lr_lung_offset_mm < 0 else "R", si_centroid_rel=zrel,
                rough_lung_L=float(lungs.sum() * np.prod(sp) / 1e6))


def binom_tail(n: int, k: int, p: float) -> float:
    """P(X ≥ k), X ~ Binomial(n, p): probability that ≥ k of n cases vote for the wrong orientation."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def load_hidden_ct(folder: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Delivered hidden CT array (exact on-disk voxel order, read-only) and spacing from the header zooms
    (NIfTI pixdim[1..3] are, by the NIfTI-1 standard, the spacings of array axes 0..2)."""
    img = nib.load(str(folder / CONFIG["HIDDEN_CT_NAME"]))
    arr = np.asanyarray(img.dataobj)
    return arr, np.asarray(img.header.get_zooms()[:3], float)


def load_case(pid: str, canonical: Optional[Sequence[str]] = None, purpose: str = "qc") -> Dict[str, Any]:
    """Load a cached LCTSC case; if `canonical` is given, permute/flip into that layout (affine and spacing updated).
    purpose ∈ {"qc", "train", "eval"}: data-preparation QC (gates G0–G5) may read all 60 patients; any model-related
    access ("train"/"eval") to an internal-test patient is blocked until the recipe is frozen (guard, §9)."""
    _guard_internal_test(pid, purpose)
    z = np.load(case_path(pid))
    d = {k: z[k] for k in z.files}
    src = tuple(str(c) for c in d["axis_codes"])
    if canonical is not None and tuple(canonical) != src:
        perm, _ = orientation_transform(src, canonical)
        shape_src = d["image_hu"].shape
        for k in ("image_hu", "lung_left", "lung_right", "lung"):
            d[k] = reorient(d[k], src, canonical)
        d["affine"] = reorient_affine(d["affine"], shape_src, src, canonical)
        d["spacing"] = np.asarray(d["spacing"])[perm]
        d["axis_codes"] = np.array(canonical)
    return d


FROZEN_RECIPE = WORK / "frozen_recipe.json"
INTERNAL_ACCESS_LOG = RESULTS / "internal_test_access_log.csv"


def is_internal_test(pid: str) -> bool:
    return pid.startswith("LCTSC-Test-")


def _guard_internal_test(pid: str, purpose: str) -> None:
    """Internal-test guard: model-related access to an LCTSC-Test-* patient before work/frozen_recipe.json exists
    raises; every internal-test access is logged with its purpose."""
    if not is_internal_test(pid):
        return
    frozen = FROZEN_RECIPE.exists()
    new = not INTERNAL_ACCESS_LOG.exists()
    with open(INTERNAL_ACCESS_LOG, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["timestamp", "run_id", "patient", "purpose", "recipe_frozen"])
        w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), RUN_ID, pid, purpose, frozen])
    if purpose in ("train", "eval") and not frozen:
        raise PermissionError(f"internal-test patient {pid} requested for '{purpose}' before the recipe is frozen")


DISPLAY_CODES = ("L", "P", "S")  # display layout: radiological convention after transposition


def three_plane(ax_row, vol: np.ndarray, codes: Sequence[str], spacing: Sequence[float], masks=(), levels=None,
                window=(-1000, 400), title=""):
    """Axial/coronal/sagittal views in radiological convention (image right = patient left), correct aspect,
    orientation letters derived from `codes`."""
    v = reorient(vol, codes, DISPLAY_CODES)
    ms = [reorient(m, codes, DISPLAY_CODES) for m, _ in masks]
    perm, _ = orientation_transform(codes, DISPLAY_CODES)
    sp = np.asarray(spacing)[perm]
    if levels is None:
        ref = ms[0] if ms else (v > -400)
        pts = np.argwhere(ref) if ref.any() else np.argwhere(np.ones_like(v, bool))
        levels = [int(np.median(pts[:, a])) for a in range(3)]
    i0, j0, k0 = levels
    views = [(v[:, :, k0].T, [m[:, :, k0].T for m in ms], sp[1] / sp[0], "axial", ("R", "L", "A", "P"), "upper"),
             (v[:, j0, :].T, [m[:, j0, :].T for m in ms], sp[2] / sp[0], "coronal", ("R", "L", "S", "I"), "lower"),
             (v[i0, :, :].T, [m[i0, :, :].T for m in ms], sp[2] / sp[1], "sagittal", ("A", "P", "S", "I"), "lower")]
    for ax, (img, mm, asp, name, (lft, rgt, top, bot), origin) in zip(ax_row, views):
        ax.imshow(img, cmap="gray", vmin=window[0], vmax=window[1], aspect=asp, origin=origin)
        for m, (_, color) in zip(mm, masks):
            if m.any():
                # contours in data coordinates (x = column, y = row) — passing `origin` here would flip them a
                # second time relative to imshow(origin="upper"); found by visual QC of the axial views
                ax.contour(m.astype(float), levels=[0.5], colors=[color], linewidths=0.6)
        ax.set_title(f"{title} {name}", fontsize=7); ax.set_xticks([]); ax.set_yticks([])
        kw = dict(transform=ax.transAxes, color="yellow", fontsize=8, fontweight="bold", ha="center", va="center")
        ax.text(0.03, 0.5, lft, **kw); ax.text(0.97, 0.5, rgt, **kw)
        ax.text(0.5, 0.96, top, **kw); ax.text(0.5, 0.04, bot, **kw)
    return levels


# %%
with Section("6", "Geometry verification and hidden-test orientation (G3)", phase=3, requires=["G0", "G1", "G2"]) as S:
    if S.active:
        meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else CONFIG["SMOKE_PATIENTS"]
        lm_csv = RESULTS / f"landmark_validation_lctsc_{MODE}.csv"
        if lm_csv.exists() and "heart_offset_mm" in pd.read_csv(lm_csv).columns:
            lm = pd.read_csv(lm_csv)
        else:
            rows = []
            for pid in patients:
                d = load_case(pid)
                r = landmark_orientation(d["image_hu"], d["spacing"])
                r.update(PatientID=pid, true_codes="".join(str(c) for c in d["axis_codes"]))
                rows.append(r); print(pid, r["codes"], r["true_codes"], flush=True)
            lm = pd.DataFrame(rows); lm.to_csv(lm_csv, index=False)

        def _true(r, grp):
            return [c for c in r["true_codes"] if AXIS_GROUP[c] == grp][0]

        def _pred(r, grp):
            return [c for c in r["codes"] if AXIS_GROUP[c] == grp][0]

        rule_ok = {
            "LR/AP axis (body width)": lm.apply(lambda r: r["lr_axis"] == [i for i, c in enumerate(r["true_codes"])
                                                                         if c in "LR"][0], axis=1),
            "AP sign (bone posterior)": lm.apply(lambda r: _pred(r, 1) == _true(r, 1), axis=1),
            "LR sign (heart left) [primary]": lm.apply(lambda r: _pred(r, 0) == _true(r, 0), axis=1),
            "LR sign (right lung larger) [auxiliary]": lm.apply(lambda r: r["lr_lungsize_code"] == _true(r, 0), axis=1),
            "SI sign (lung centroid toward base)": lm.apply(lambda r: _pred(r, 2) == _true(r, 2), axis=1),
        }
        acc = {k: (int(v.sum()), len(v)) for k, v in rule_ok.items()}
        print("landmark rule accuracy on LCTSC (known DICOM orientation):", acc)
        print("LCTSC failures:", {k: lm.PatientID[~v].tolist() for k, v in rule_ok.items() if (~v).any()})

        hid_csv = RESULTS / "landmark_hidden.csv"
        if hid_csv.exists() and "heart_offset_mm" in pd.read_csv(hid_csv).columns:
            hid = pd.read_csv(hid_csv)
        else:
            hid = []
            for p in sorted(x for x in HIDDEN_DIR.iterdir() if x.is_dir()):
                if not (p / CONFIG["HIDDEN_CT_NAME"]).exists():
                    continue
                arr, sp = load_hidden_ct(p)
                r = landmark_orientation(arr, sp)
                r.update(patient=p.name, shape=str(arr.shape), zooms=str(tuple(sp)))
                hid.append(r); print(p.name, r["codes"], flush=True)
            hid = pd.DataFrame(hid); hid.to_csv(hid_csv, index=False)
        print(hid[["patient", "codes", "ap_bone_offset_mm", "heart_offset_mm", "lr_lungsize_code",
                   "si_centroid_rel"]].round(3).to_string(index=False))
        # per-axis majority vote and the binomial probability that the majority is wrong
        n = len(hid)
        consensus, p_wrong = [], {}
        axis_rules = {0: "LR sign (heart left) [primary]", 1: "AP sign (bone posterior)",
                      2: "SI sign (lung centroid toward base)"}
        for ax in range(3):
            letters = hid["codes"].str[ax]
            top = letters.value_counts()
            consensus.append(top.index[0])
            ok_, tot = acc[axis_rules[AXIS_GROUP[top.index[0]]]] if ax != 2 else acc[axis_rules[2]]
            err = max(1 - ok_ / tot, 1 / (2 * tot))   # never assume a zero error rate
            p_wrong[f"axis{ax}={top.index[0]}"] = dict(votes=f"{int(top.iloc[0])}/{n}", rule_error=round(err, 3),
                                                       p_majority_wrong=binom_tail(n, int(top.iloc[0]), err))
        HIDDEN_CODES = tuple(consensus)
        print("consensus", HIDDEN_CODES, json.dumps(p_wrong, indent=1))
        CANONICAL = HIDDEN_CODES
        g3 = Gate("G3")
        g3.check("primary NIfTI↔ct.npy comparison", None, "", "array_equal after stated permutation", critical=False,
                 status="NOT_RUN", detail="this release provides only CT.nii.gz (no ct.npy); masks are produced on "
                                          "the NIfTI array grid as loaded by nibabel")
        g3.check("NIfTI orientation codes available", False, "qform_code=sform_code=0", "> 0", critical=False,
                 detail="aff2axcodes would return nibabel's fallback 'LAS' — not evidence")
        for k in ("LR/AP axis (body width)", "AP sign (bone posterior)", "LR sign (heart left) [primary]",
                  "SI sign (lung centroid toward base)"):
            a, b = acc[k]
            g3.check(f"rule accuracy on LCTSC: {k}", a / b >= 0.85, f"{a}/{b}", "≥ 85 % (provisional)")
        a, b = acc["LR sign (right lung larger) [auxiliary]"]
        g3.check("auxiliary rule (right lung larger) reported", True, f"{a}/{b}", "reported only", critical=False)
        worst = max(v["p_majority_wrong"] for v in p_wrong.values())
        g3.check("hidden: probability that the per-axis majority is wrong", worst < 1e-3, f"max {worst:.2e}",
                 "< 1e-3 (binomial, rule error rate from LCTSC)", detail=json.dumps(p_wrong))
        unanimous = bool((hid["codes"] == "".join(HIDDEN_CODES)).all())
        g3.check("hidden cases unanimous on every axis", unanimous,
                 hid["codes"].value_counts().to_dict(), "unanimous", critical=False,
                 detail="dissenting cases are attributed to the rule's error rate (LCTSC-measured)")
        sp_ok = all(abs(eval(z)[2] - 3.0) < 0.01 for z in hid["zooms"]) and \
            all(88 <= eval(s)[2] <= 134 for s in hid["shape"])
        g3.check("slice axis consistency (axis 2: 3.0 mm, 88–134 slices)", sp_ok, "ok" if sp_ok else "mismatch", "true")
        g3.check("👤 anatomical figures reviewed (spine posterior, heart left, liver right, apices superior)",
                 approved("APPROVAL-G3"), "", "student approval (decision log APPROVAL-G3)", critical=False,
                 detail="figures/orientation/hidden_vs_train_canonical.png")
        g3.write()
        verdict = "PROVISIONAL"
        print("HIDDEN_CODES", HIDDEN_CODES, "verdict", verdict)
        (RESULTS / "canonical_codes.json").write_text(json.dumps({"canonical_codes": "".join(CANONICAL),
                                                                  "verdict": verdict, "p_majority_wrong": p_wrong,
                                                                  "rule_accuracy_lctsc": acc}, indent=2))
        log_decision("D-ORIENT", 3, "Canonical array orientation and hidden-test axis directions",
                     "trust nibabel fallback affine (LAS); NIfTI header (codes 0 → unavailable); anatomical landmarks",
                     f"rule accuracy on LCTSC {acc}; hidden majority-wrong probabilities {p_wrong}",
                     f"canonical = hidden layout {''.join(CANONICAL)}; LCTSC arrays reoriented by explicit "
                     f"permutation/flips from native LPS codes; hidden arrays never re-indexed",
                     "Working in the delivered index order guarantees voxel correspondence of the output; only the "
                     "anatomical direction of the axes must match training, which landmarks establish (PROVISIONAL).",
                     status="provisional")
CANONICAL = tuple(json.loads((RESULTS / "canonical_codes.json").read_text())["canonical_codes"]) \
    if (RESULTS / "canonical_codes.json").exists() else ("L", "P", "S")
print("CANONICAL axis codes:", CANONICAL)

# %% [markdown]
# ## 7 EDA & visual QC
#
# **WHAT.** QC gallery (all patients), hidden-test orientation figures, HU histograms per site, two-window comparison,
# and the "equal shape is not alignment" demonstration.
#
# **WHY.** Lab L08: overlay QC is the final check that a mask lies on the correct slice and anatomy. Gate numbers can
# hide a systematic error that the eye sees immediately.
#
# **HOW.** Three planes at the lung centroid, radiological display (image right = patient left), aspect ratio from
# spacing, window [−1000, 400] HU, `Lung_L` red, `Lung_R` blue. Orientation letters are derived from the axis codes —
# if the anatomy contradicts the letters, the codes are wrong.

# %%
with Section("7", "EDA and visual QC", phase=3, requires=["G0", "G1", "G2"]) as S:
    if S.active:
        meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else CONFIG["SMOKE_PATIENTS"]
        # --- QC gallery (one page per 6 patients) ---
        for page in range(0, len(patients), 6):
            chunk = patients[page:page + 6]
            fig, axs = plt.subplots(len(chunk), 3, figsize=(9, 3 * len(chunk)))
            axs = np.atleast_2d(axs)
            for r, pid in enumerate(chunk):
                d = load_case(pid, CANONICAL)
                three_plane(axs[r], d["image_hu"], CANONICAL, d["spacing"],
                            masks=[(d["lung_left"], "red"), (d["lung_right"], "deepskyblue")], title=pid)
            fig.suptitle("QC gallery: Lung_L red, Lung_R blue (window [−1000, 400] HU)", fontsize=9)
            savefig(fig, f"qc/qc_gallery_{page // 6 + 1:02d}.png")
        # --- hidden test: same display in canonical orientation (landmark verdict) + one training case ---
        hp = [p for p in sorted(HIDDEN_DIR.iterdir()) if p.is_dir() and (p / CONFIG["HIDDEN_CT_NAME"]).exists()]
        fig, axs = plt.subplots(len(hp) + 1, 3, figsize=(9, 3 * (len(hp) + 1)))
        d = load_case(patients[0], CANONICAL)
        three_plane(axs[0], d["image_hu"], CANONICAL, d["spacing"], masks=[(d["lung"], "lime")],
                    title=f"TRAIN {patients[0]}")
        for r, p in enumerate(hp, start=1):
            arr, sp = load_hidden_ct(p)
            three_plane(axs[r], arr.astype(np.float32), CANONICAL, sp, title=f"HIDDEN {p.name}")
        fig.suptitle(f"Orientation check: hidden arrays displayed assuming codes {''.join(CANONICAL)}", fontsize=9)
        savefig(fig, "orientation/hidden_vs_train_canonical.png")
        # --- equal shapes are not alignment ---
        d = load_case(patients[0], CANONICAL)
        flipped = d["lung"][:, :, ::-1]
        inter = int((flipped & d["lung"]).sum())
        dice_flip = 2 * inter / (int(flipped.sum()) + int(d["lung"].sum()))
        lr = d["lung"][::-1]
        dice_lr = 2 * int((lr & d["lung"]).sum()) / (2 * int(d["lung"].sum()))
        print(f"{patients[0]}: identical shape {flipped.shape}; Dice(true, cranio-caudal flip) = {dice_flip:.3f}; "
              f"Dice(true, left-right flip) = {dice_lr:.3f}")
        (RESULTS / "flip_demo.json").write_text(json.dumps(dict(patient=patients[0], dice_si_flip=dice_flip,
                                                                dice_lr_flip=dice_lr)))
        # --- HU histograms per site (lung union and whole body) ---
        fig, ax = plt.subplots(1, 1, figsize=(6, 3.5))
        for site, color in zip(("S1", "S2", "S3"), ("C0", "C1", "C2")):
            vals = []
            for pid in [p for p in patients if f"-{site}-" in p][:4]:
                d = load_case(pid)
                vals.append(d["image_hu"][d["lung"] > 0][::50])
            if vals:
                ax.hist(np.concatenate(vals), bins=120, range=(-1100, 200), histtype="step", density=True,
                        color=color, label=f"{site} (≤4 patients)")
        ax.set_xlabel("HU"); ax.set_ylabel("density"); ax.set_title("HU inside the reference lung mask, per site")
        ax.legend(); savefig(fig, "eda/hu_hist_lung_per_site.png")
        # --- same slice, two windows ---
        d = load_case(patients[0], CANONICAL)
        fig, axs = plt.subplots(1, 2, figsize=(8, 4))
        k = int(np.argwhere(d["lung"])[:, 2].mean())
        v = reorient(d["image_hu"], CANONICAL, DISPLAY_CODES)[:, :, k].T
        for ax, w in zip(axs, ((-1000, 400), (-160, 240))):
            ax.imshow(v, cmap="gray", vmin=w[0], vmax=w[1]); ax.set_title(f"window {w} HU"); ax.axis("off")
        savefig(fig, "eda/two_windows.png")

# %% [markdown]
# **Interpretation (§7).** In the orientation figure the spine must be at the bottom of every axial view (posterior),
# the heart on the image right (patient left), the liver dome under the image-left (patient right) hemidiaphragm in the
# coronal view, and the apices at the top. An identically shaped but flipped mask is badly wrong: for
# `LCTSC-Test-S1-101`, Dice = 0.659 after a cranio-caudal flip and 0.732 after a left-right flip
# (`results/flip_demo.json`) — shape equality says nothing about alignment.

# %% [markdown]
# ## 8 CT preprocessing & normalisation (→ G4)
#
# **WHAT.** One input-only function `preprocess_ct(ct_hu, spacing, codes) → (x, GridMapping)` used for training,
# validation, internal test and hidden test, and its exact inverse `restore_to_grid(score, mapping)`.
#
# **WHY.** The assignment requires identical intensity preprocessing everywhere and a mask on the delivered grid.
# Every geometric operation must therefore be recorded and invertible. Physics: HU is a calibrated attenuation scale
# (water 0, air −1000), so a *fixed* window keeps intensities comparable across scanners — unlike per-volume z-scoring.
# Windowing selects information, normalisation rescales it (Lab L08).
#
# **HOW.**
# 1. Reorient to the canonical codes (explicit permutation/flips; identity for the hidden test).
# 2. Clip HU to [−1024, 1000] — exactly the range of the hidden release.
# 3. Body mask (> −500 HU → opening → largest component → per-slice hole filling) → bounding box + 10 mm margin → crop.
#    (Lab L10 recommends a soft-tissue seed in [−100, 100] HU; the −500 HU threshold also includes fat and is more
#    robust at the skin. It is input-only.)
# 4. Resample to ≈ 2.0 × 2.0 × 3.0 mm with trilinear interpolation, explicit output shape
#    $n_\text{out} = \mathrm{round}(n_\text{in} s / t)$ and the centre-aligned map $c = (o + ½)\,z - ½$,
#    $z = n_\text{in}/n_\text{out}$ (exact inverse $o = (c + ½)/z - ½$).
# 5. Window [−1000, 400] HU → [0, 1]. 6. Pad (value 0 = air) to a multiple of 16 and at least the patch size.
#
# `restore_to_grid` unpads, inverse-resamples the **soft score** linearly onto the crop grid, pastes it into an
# explicit zero background, undoes the reorientation; thresholding happens only afterwards on the delivered grid.
# Verified by G4: round trip on all 36 development patients, an asymmetric phantom, crop safety on all 60 patients,
# and training-path = inference-path equality.

# %%
@dataclass
class GridMapping:
    """Everything needed to map between the delivered grid and the model grid (JSON-serialisable)."""
    src_codes: Tuple[str, str, str]
    dst_codes: Tuple[str, str, str]
    orig_shape: Tuple[int, int, int]          # delivered array shape (source layout)
    canon_shape: Tuple[int, int, int]         # shape after reorientation
    spacing: Tuple[float, float, float]       # mm, canonical axis order
    crop_lo: Tuple[int, int, int]
    crop_hi: Tuple[int, int, int]             # exclusive
    zoom: Tuple[float, float, float]          # input voxels per output voxel (n_in / n_out)
    resampled_shape: Tuple[int, int, int]
    padded_shape: Tuple[int, int, int]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @staticmethod
    def from_json(s: str) -> "GridMapping":
        d = json.loads(s)
        return GridMapping(**{k: tuple(v) for k, v in d.items()})

    @property
    def effective_spacing(self) -> np.ndarray:
        return np.asarray(self.spacing) * np.asarray(self.zoom)


def _resample(arr: np.ndarray, zoom: Sequence[float], out_shape: Sequence[int], order: int, inverse: bool) -> np.ndarray:
    """Axis-aligned resampling with the centre-aligned map (a map_coordinates call with an affine coordinate map).
    forward: input coord c = (o + ½)·z − ½ ; inverse: c = (o + ½)/z − ½."""
    z = np.asarray(zoom, float)
    if inverse:
        matrix, offset = 1.0 / z, 0.5 / z - 0.5
    else:
        matrix, offset = z, 0.5 * z - 0.5
    return ndi.affine_transform(arr, matrix, offset=offset, output_shape=tuple(int(s) for s in out_shape),
                                order=order, mode="nearest", prefilter=False)


def compute_mapping(ct_hu: np.ndarray, spacing: Sequence[float], codes: Sequence[str],
                    min_shape: Sequence[int] = (0, 0, 0)) -> Tuple[GridMapping, np.ndarray]:
    """Input-only geometry: reorientation, body crop, resampled and padded shapes. Returns mapping and canonical CT."""
    codes = tuple(str(c) for c in codes)
    perm, _ = orientation_transform(codes, CANONICAL)
    ct_c = reorient(ct_hu, codes, CANONICAL).astype(np.float32)
    np.clip(ct_c, *CONFIG["HU_CLIP"], out=ct_c)
    sp = np.asarray(spacing, float)[perm]
    body = body_mask(ct_c, CONFIG["BODY_THRESHOLD_HU"])
    if body.any():
        pts = np.argwhere(body)
        lo, hi = pts.min(0), pts.max(0) + 1
    else:
        lo, hi = np.zeros(3, int), np.array(ct_c.shape)
    m = np.ceil(CONFIG["CROP_MARGIN_MM"] / sp).astype(int)
    lo = np.maximum(lo - m, 0); hi = np.minimum(hi + m, ct_c.shape)
    crop = hi - lo
    tgt = np.asarray(CONFIG["TARGET_SPACING"], float)
    out = np.maximum(1, np.round(crop * sp / tgt)).astype(int)
    zoom = crop / out
    pm = CONFIG["PAD_MULTIPLE"]
    padded = np.maximum(np.ceil(out / pm) * pm, np.asarray(min_shape)).astype(int)
    padded = (np.ceil(padded / pm) * pm).astype(int)
    gm = GridMapping(codes, tuple(CANONICAL), tuple(int(s) for s in ct_hu.shape), tuple(int(s) for s in ct_c.shape),
                     tuple(float(s) for s in sp), tuple(int(v) for v in lo), tuple(int(v) for v in hi),
                     tuple(float(v) for v in zoom), tuple(int(v) for v in out), tuple(int(v) for v in padded))
    return gm, ct_c


def forward_grid(arr_canon: np.ndarray, gm: GridMapping, order: int, pad_value: float = 0.0) -> np.ndarray:
    """Canonical-layout array → crop → resample → pad (geometry only, no intensity change)."""
    lo, hi = gm.crop_lo, gm.crop_hi
    c = arr_canon[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    r = _resample(c.astype(np.float32), gm.zoom, gm.resampled_shape, order, inverse=False)
    out = np.full(gm.padded_shape, pad_value, np.float32)
    rs = gm.resampled_shape
    out[:rs[0], :rs[1], :rs[2]] = r
    return out


def normalise_hu(ct_clipped: np.ndarray) -> np.ndarray:
    lo, hi = CONFIG["WINDOW"]
    return ((np.clip(ct_clipped, lo, hi) - lo) / (hi - lo)).astype(np.float32)


def preprocess_ct(ct_hu: np.ndarray, spacing: Sequence[float], codes: Sequence[str],
                  min_shape: Sequence[int] = (0, 0, 0)) -> Tuple[np.ndarray, GridMapping]:
    """THE single input-only preprocessing function (train / val / internal test / hidden test)."""
    gm, ct_c = compute_mapping(ct_hu, spacing, codes, min_shape)
    x = forward_grid(normalise_hu(ct_c), gm, order=1, pad_value=0.0)
    return x, gm


def forward_label(mask: np.ndarray, gm: GridMapping) -> np.ndarray:
    """Reference mask → model grid (training target): linear interpolation of the 0/1 mask, threshold 0.5."""
    m = reorient(mask, gm.src_codes, gm.dst_codes)
    return (forward_grid(m.astype(np.float32), gm, order=1) >= 0.5).astype(np.uint8)


def restore_to_grid(score: np.ndarray, gm: GridMapping, order: int = 1) -> np.ndarray:
    """Model-grid score → delivered grid. order=1 for soft scores (threshold afterwards), order=0 for categorical."""
    rs = gm.resampled_shape
    s = score[:rs[0], :rs[1], :rs[2]].astype(np.float32)
    lo, hi = np.asarray(gm.crop_lo), np.asarray(gm.crop_hi)
    back = _resample(s, gm.zoom, hi - lo, order, inverse=True)
    full = np.zeros(gm.canon_shape, np.float32)                       # explicit background outside the crop
    full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = back
    out = reorient(full, gm.dst_codes, gm.src_codes)
    assert out.shape == tuple(gm.orig_shape)
    return out


def dice_binary(p: np.ndarray, g: np.ndarray) -> float:
    """Assignment Dice: 2|P∩G|/(|P|+|G|), no smoothing; empty vs empty = 1, empty vs non-empty = 0."""
    p = p.astype(bool); g = g.astype(bool)
    sp, sg = int(p.sum()), int(g.sum())
    if sp + sg == 0:
        return 1.0
    return 2.0 * int((p & g).sum()) / (sp + sg)


def phantom_test() -> Dict[str, Any]:
    """Asymmetric phantom: non-cubic, anisotropic, distinct octant markers, non-canonical source codes.
    (a) target spacing = native spacing → nearest forward + inverse must reproduce the labels exactly;
    (b) real target spacing → every octant marker centroid must move < 1 target voxel (detects flips/permutations)."""
    shape = (61, 47, 29); sp = (0.8, 1.1, 2.7); codes = ("R", "S", "A")   # deliberately unusual
    hu = np.full(shape, -1024.0, np.float32)
    lab = np.zeros(shape, np.int16)
    body = (slice(6, 55), slice(5, 42), slice(3, 26))
    hu[body] = 40.0
    mid = [(b.start + b.stop) // 2 for b in body]
    k = 1
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                sl = tuple(slice(body[i].start + 2, mid[i] - 1) if s == 0 else slice(mid[i] + 1, body[i].stop - 2)
                           for i, s in enumerate((a, b, c)))
                # asymmetric block inside each octant (corner-anchored)
                sl = tuple(slice(s.start, s.start + max(2, (s.stop - s.start) * (i + 2) // 5)) for i, s in enumerate(sl))
                lab[sl] = k; k += 1
    res = {}
    saved = CONFIG["TARGET_SPACING"]
    try:
        perm, _ = orientation_transform(codes, CANONICAL)
        CONFIG["TARGET_SPACING"] = tuple(np.asarray(sp)[perm])
        gm, _ = compute_mapping(hu, sp, codes)
        lab_c = reorient(lab, codes, CANONICAL)
        fwd = forward_grid(lab_c.astype(np.float32), gm, order=0)
        back = restore_to_grid(fwd, gm, order=0)
        res["identity_exact"] = bool(np.array_equal(back.astype(np.int16), lab))
        CONFIG["TARGET_SPACING"] = saved
        gm2, _ = compute_mapping(hu, sp, codes)
        fwd2 = forward_grid(lab_c.astype(np.float32), gm2, order=0)
        back2 = restore_to_grid(fwd2, gm2, order=0)
        shifts = []
        for v in range(1, 9):
            c0 = np.argwhere(lab == v).mean(0) * np.asarray(sp)
            c1 = np.argwhere(back2 == v).mean(0) * np.asarray(sp)
            shifts.append(float(np.linalg.norm(c0 - c1)))
        res["max_centroid_shift_mm"] = max(shifts)
        res["target_voxel_mm"] = float(min(CONFIG["TARGET_SPACING"]))
    finally:
        CONFIG["TARGET_SPACING"] = saved
    return res

# %% [markdown]
# ## 9 Patient-level split (→ G5)
#
# **WHAT.** Development = the 36 `LCTSC-Train-*` patients → 27 train / 9 validation (3 validation patients per site,
# random within site, fixed seed). Internal test = the 24 `LCTSC-Test-*` patients, untouched until the recipe is frozen.
#
# **WHY.** The assignment: split by source patient before any slicing, patching or augmentation; use the challenge's
# designated training cases; select everything on validation only. Stratifying by site keeps each scanner/protocol
# represented in validation (n = 9 is small: one bad patient moves the mean by ≈ 0.1/9).
#
# **HOW.** `results/split.json` with seed; the internal-test guard (§6) raises on any model-related access before
# `work/frozen_recipe.json` exists and logs every access. Gate G5 checks overlap, site coverage and the guard.

# %%
SPLIT_FILE = RESULTS / "split.json"


def make_split(seed: int) -> Dict[str, Any]:
    meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
    pids = sorted(meta["PatientID"].unique())
    dev = [p for p in pids if p.startswith("LCTSC-Train-")]
    test = [p for p in pids if p.startswith("LCTSC-Test-")]
    rng = np.random.default_rng(seed)
    val = []
    for site in ("S1", "S2", "S3"):
        cand = sorted(p for p in dev if f"-{site}-" in p)
        val += sorted(rng.choice(cand, 3, replace=False).tolist())
    train = sorted(set(dev) - set(val))
    return dict(seed=seed, train=train, validation=sorted(val), internal_test=test,
                rule="LCTSC-Train-* = development (27 train / 9 val, 3 val per site); LCTSC-Test-* = internal test")


def site_of(pid: str) -> str:
    return pid.split("-")[2]


def smoke_subset(split: Dict[str, Any]) -> List[str]:
    """Smoke subset restricted to the training partition (2×S1, 2×S2, 1×S3)."""
    out = []
    for site, n in (("S1", 2), ("S2", 2), ("S3", 1)):
        out += [p for p in split["train"] if site_of(p) == site][:n]
    return out

# %% [markdown]
# ## 10 Dataset & loader
#
# **WHAT.** A RAM cache of preprocessed development volumes (`float32` image, `uint8` label, mapping) and a patch
# sampler; Gaussian-weighted sliding-window inference for full volumes.
#
# **WHY.** On macOS, `DataLoader` workers are spawned processes that cannot pickle classes defined in a notebook, so
# `num_workers=0` and an in-RAM cache are used (Lab L10's generator idea: load only what is needed, here once).
# Foreground-centred sampling (p = 0.5) balances lung and non-lung context; random-in-body sampling teaches the
# network what is *not* lung (bowel gas, trachea outside the lung, external air).
#
# **HOW.** Patches of the benchmarked size; centre drawn from lung voxels (p = 0.5) or from body voxels; patch kept
# inside the padded volume. Sliding window: step = patch/2 (overlap 0.5), each patch prediction weighted by a Gaussian
# (σ = patch/8) so that low-context patch borders count less; weights are normalised voxel-wise.

# %%
PREP = WORK / "prep"
PREP.mkdir(exist_ok=True)


def prep_case(pid: str, min_shape: Sequence[int], purpose: str) -> Dict[str, Any]:
    """Preprocessed case (cached as work/prep/<pid>.npz; regenerated if the preprocessing config changed)."""
    key = hashlib.sha1(json.dumps([CONFIG["HU_CLIP"], CONFIG["WINDOW"], CONFIG["BODY_THRESHOLD_HU"],
                                   CONFIG["CROP_MARGIN_MM"], CONFIG["TARGET_SPACING"], CONFIG["PAD_MULTIPLE"],
                                   list(min_shape), list(CANONICAL)]).encode()).hexdigest()[:10]
    f = PREP / f"{pid}_{key}.npz"
    _guard_internal_test(pid, purpose)
    if f.exists():
        z = np.load(f)
        return dict(pid=pid, x=z["x"], y=z["y"], mapping=GridMapping.from_json(str(z["mapping"])))
    d = load_case(pid, purpose="qc")   # guard already applied above with the real purpose
    codes = tuple(str(c) for c in d["axis_codes"])
    x, gm = preprocess_ct(d["image_hu"].astype(np.float32), d["spacing"], codes, min_shape)
    y = forward_label(d["lung"], gm)
    np.savez(f, x=x, y=y, mapping=gm.to_json())
    return dict(pid=pid, x=x, y=y, mapping=gm)


class PatchSampler(torch.utils.data.Dataset):
    """Infinite patch sampler over RAM-cached volumes (index argument ignored; randomness from own RNG)."""

    def __init__(self, cases: List[Dict[str, Any]], patch: Sequence[int], fg_prob: float, augment: bool, seed: int,
                 n: int = 10 ** 9):
        self.cases, self.patch, self.fg_prob, self.augment, self.n = cases, tuple(patch), fg_prob, augment, n
        self.rng = np.random.default_rng(seed)
        for c in self.cases:
            c["fg_idx"] = np.argwhere(c["y"] > 0)[::7]
            c["body_idx"] = np.argwhere(c["x"] > (CONFIG["BODY_THRESHOLD_HU"] - CONFIG["WINDOW"][0]) /
                                        (CONFIG["WINDOW"][1] - CONFIG["WINDOW"][0]))[::29]

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        c = self.cases[self.rng.integers(len(self.cases))]
        pool = c["fg_idx"] if (self.rng.random() < self.fg_prob and len(c["fg_idx"])) else c["body_idx"]
        centre = pool[self.rng.integers(len(pool))] if len(pool) else np.array(c["x"].shape) // 2
        if self.augment:
            x, y = augment_patch(c["x"], c["y"], centre, self.patch, c["mapping"].effective_spacing, self.rng)
        else:
            x, y = crop_patch(c["x"], c["y"], centre, self.patch)
        return x[None], y[None]


def crop_patch(x: np.ndarray, y: np.ndarray, centre: np.ndarray, patch: Sequence[int]):
    start = np.clip(np.asarray(centre) - np.asarray(patch) // 2, 0, np.asarray(x.shape) - np.asarray(patch))
    sl = tuple(slice(int(s), int(s) + int(p)) for s, p in zip(start, patch))
    return x[sl].astype(np.float32), y[sl].astype(np.float32)


def batch_from(sampler: PatchSampler, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = zip(*[sampler[0] for _ in range(bs)])
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def gaussian_importance(patch: Sequence[int]) -> np.ndarray:
    g = np.ones(patch, np.float32)
    for ax, n in enumerate(patch):
        c = (n - 1) / 2; s = n / 8
        w = np.exp(-0.5 * ((np.arange(n) - c) / s) ** 2).astype(np.float32)
        shape = [1, 1, 1]; shape[ax] = n
        g = g * w.reshape(shape)
    g /= g.max()
    return np.maximum(g, 1e-3)


@torch.no_grad()
def sliding_window_predict(model: nn.Module, x: np.ndarray, patch: Sequence[int], overlap: float = 0.5,
                           batch: int = 2) -> np.ndarray:
    """Full-volume soft score in [0, 1] on the model grid (x already padded to ≥ patch)."""
    model.eval()
    patch = tuple(int(p) for p in patch)
    steps = []
    for n, p in zip(x.shape, patch):
        st = max(1, int(p * (1 - overlap)))
        pos = list(range(0, max(n - p, 0) + 1, st))
        if pos[-1] != n - p:
            pos.append(n - p)
        steps.append(pos)
    w = gaussian_importance(patch)
    acc = np.zeros(x.shape, np.float32); wsum = np.zeros(x.shape, np.float32)
    coords = [(i, j, k) for i in steps[0] for j in steps[1] for k in steps[2]]
    for b0 in range(0, len(coords), batch):
        cb = coords[b0:b0 + batch]
        xb = np.stack([x[i:i + patch[0], j:j + patch[1], k:k + patch[2]] for i, j, k in cb])[:, None]
        pr = torch.sigmoid(model(torch.from_numpy(xb).to(DEVICE))).float().cpu().numpy()[:, 0]
        for (i, j, k), p in zip(cb, pr):
            acc[i:i + patch[0], j:j + patch[1], k:k + patch[2]] += p * w
            wsum[i:i + patch[0], j:j + patch[1], k:k + patch[2]] += w
    return acc / np.maximum(wsum, 1e-8)

# %% [markdown]
# ## 11 Augmentation
#
# **WHAT.** Synchronised spatial augmentation (rotation, isotropic scaling; translation is provided by random patch
# placement) and intensity augmentation (Gaussian noise, mild blur, ±10 % contrast about water, ±20 HU offset).
#
# **WHY.** Lab L09: with ~60 cases (here 27 training patients) the model must see *plausible* variability: patient
# positioning (small rotations, mostly about the cranio-caudal axis), body size (scaling), scanner noise and
# calibration drift (a few HU). **No left–right mirroring**: it would create situs-inversus anatomy (heart on the right),
# which never occurs in the test population. No arbitrary HU remapping: HU is a calibrated physical scale.
#
# **HOW.** One affine map applied in *millimetres*: $\mathbf c_\text{in} = S^{-1} R\,S\,(\mathbf o - \mathbf o_c)/s +
# \mathbf c$, with $S = \mathrm{diag}(\text{spacing})$ so that rotations are rigid in physical space despite anisotropic
# voxels. The CT is interpolated linearly, the mask with nearest neighbour (stays categorical, Lab L09). Out-of-volume
# samples are filled with 0 (= −1000 HU, air), which is physically what lies outside the body crop. Contrast: the
# scaling is about 0 HU (water), so $\text{HU}' = c\,\text{HU} + b$; noise σ ≤ 15 HU ≈ 0.011 normalised units.

# %%
AUG = dict(p_rot=0.3, rot_cc_deg=10.0, rot_other_deg=5.0, p_scale=0.3, scale=(0.9, 1.1),
           p_noise=0.3, noise_sigma_hu=15.0, p_blur=0.15, blur_sigma_vox=(0.5, 1.0),
           p_contrast=0.3, contrast=(0.9, 1.1), p_offset=0.3, offset_hu=20.0)


def _rot(axis: int, deg: float) -> np.ndarray:
    t = np.deg2rad(deg); c, s = np.cos(t), np.sin(t)
    a, b = [i for i in range(3) if i != axis]
    R = np.eye(3); R[a, a] = c; R[a, b] = -s; R[b, a] = s; R[b, b] = c
    return R


def augment_patch(x: np.ndarray, y: np.ndarray, centre: np.ndarray, patch: Sequence[int], spacing: np.ndarray,
                  rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Synchronised augmentation of one patch around `centre` (canonical axes: 2 = cranio-caudal)."""
    patch = np.asarray(patch)
    R = np.eye(3); s = 1.0
    if rng.random() < AUG["p_rot"]:
        R = _rot(2, rng.uniform(-AUG["rot_cc_deg"], AUG["rot_cc_deg"])) @ \
            _rot(0, rng.uniform(-AUG["rot_other_deg"], AUG["rot_other_deg"])) @ \
            _rot(1, rng.uniform(-AUG["rot_other_deg"], AUG["rot_other_deg"]))
    if rng.random() < AUG["p_scale"]:
        s = rng.uniform(*AUG["scale"])
    if np.allclose(R, np.eye(3)) and s == 1.0:
        xp, yp = crop_patch(x, y, centre, patch)
    else:
        start = np.clip(np.asarray(centre) - patch // 2, 0, np.asarray(x.shape) - patch)
        c_in = start + (patch - 1) / 2.0
        S = np.diag(spacing); M = np.linalg.inv(S) @ R @ S / s
        offset = c_in - M @ ((patch - 1) / 2.0)
        xp = ndi.affine_transform(x, M, offset=offset, output_shape=tuple(patch), order=1, mode="constant", cval=0.0)
        yp = ndi.affine_transform(y, M, offset=offset, output_shape=tuple(patch), order=0, mode="constant", cval=0)
        xp, yp = xp.astype(np.float32), yp.astype(np.float32)
    lo, hi = CONFIG["WINDOW"]; width = hi - lo
    if rng.random() < AUG["p_contrast"] or rng.random() < AUG["p_offset"]:
        c = rng.uniform(*AUG["contrast"]) if rng.random() < AUG["p_contrast"] else 1.0
        b = rng.uniform(-AUG["offset_hu"], AUG["offset_hu"]) if rng.random() < AUG["p_offset"] else 0.0
        hu = xp * width + lo
        xp = ((c * hu + b) - lo) / width
    if rng.random() < AUG["p_blur"]:
        xp = ndi.gaussian_filter(xp, rng.uniform(*AUG["blur_sigma_vox"]))
    if rng.random() < AUG["p_noise"]:
        xp = xp + rng.normal(0, rng.uniform(0, AUG["noise_sigma_hu"]) / width, xp.shape).astype(np.float32)
    return np.clip(xp, 0, 1).astype(np.float32), yp


# %%
with Section("8-11", "Preprocessing, G4, split (G5), loader and augmentation gallery", phase=4,
             requires=["G0", "G1", "G2", "G3"], approvals=["APPROVAL-G3"]) as S:
    if S.active:
        meta = pd.read_csv(ROOT / CONFIG["META_CSV"])
        all_p = sorted(meta["PatientID"].unique())
        dev = [p for p in all_p if p.startswith("LCTSC-Train-")]
        if MODE == "smoke":
            dev = CONFIG["SMOKE_PATIENTS"]
        g4 = Gate("G4")
        # --- round trip on development patients (preprocessing resolution ceiling) ---
        rt_rows = []
        for pid in dev:
            d = load_case(pid, purpose="qc")
            codes = tuple(str(c) for c in d["axis_codes"])
            gm, _ = compute_mapping(d["image_hu"].astype(np.float32), d["spacing"], codes)
            lab = forward_label(d["lung"], gm)
            back = restore_to_grid(lab.astype(np.float32), gm, order=1) >= 0.5
            sp = np.asarray(d["spacing"])
            c0 = np.argwhere(d["lung"]).mean(0) * sp; c1 = np.argwhere(back).mean(0) * sp
            rt_rows.append(dict(PatientID=pid, dice_roundtrip=dice_binary(back, d["lung"]),
                                centroid_shift_mm=float(np.linalg.norm(c0 - c1)),
                                eff_spacing=str(tuple(np.round(gm.effective_spacing, 3))),
                                resampled_shape=str(gm.resampled_shape)))
        rtdf = pd.DataFrame(rt_rows); rtdf.to_csv(RESULTS / f"g4_roundtrip_{MODE}.csv", index=False)
        print(rtdf.describe().to_string())
        g4.check("round-trip Dice ≥ 0.99 (resolution ceiling, target)", bool((rtdf.dice_roundtrip >= 0.99).all()),
                 f"mean {rtdf.dice_roundtrip.mean():.4f}, min {rtdf.dice_roundtrip.min():.4f}, max "
                 f"{rtdf.dice_roundtrip.max():.4f}", "≥ 0.99 per patient (target)", critical=False)
        tv = min(CONFIG["TARGET_SPACING"])
        g4.check("centroid shift < 1 target voxel (mapping bug detector)", bool((rtdf.centroid_shift_mm < tv).all()),
                 f"max {rtdf.centroid_shift_mm.max():.3f} mm", f"< {tv} mm")
        ph = phantom_test()
        g4.check("asymmetric phantom: identity-spacing nearest round trip exact", ph["identity_exact"],
                 ph["identity_exact"], "exact equality")
        g4.check("asymmetric phantom: octant centroids < 1 target voxel after real resampling",
                 ph["max_centroid_shift_mm"] < ph["target_voxel_mm"], f"{ph['max_centroid_shift_mm']:.3f} mm",
                 f"< {ph['target_voxel_mm']} mm")
        # --- crop never cuts annotated lung (all patients, data-prep QC) ---
        crop_rows = []
        for pid in (all_p if MODE == "full" else dev):
            d = load_case(pid, CANONICAL, purpose="qc")
            gm, _ = compute_mapping(d["image_hu"].astype(np.float32), d["spacing"], CANONICAL)
            lo, hi = np.asarray(gm.crop_lo), np.asarray(gm.crop_hi)
            inside = d["lung"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].sum()
            pts = np.argwhere(d["lung"])
            margin = np.minimum(pts.min(0) - lo, hi - 1 - pts.max(0)) * np.asarray(d["spacing"])
            crop_rows.append(dict(PatientID=pid, lung_outside_crop=int(d["lung"].sum() - inside),
                                  min_margin_mm=float(margin.min())))
        cdf = pd.DataFrame(crop_rows); cdf.to_csv(RESULTS / f"g4_crop_safety_{MODE}.csv", index=False)
        g4.check("body crop never cuts annotated lung", bool((cdf.lung_outside_crop == 0).all()),
                 f"{int(cdf.lung_outside_crop.sum())} voxels outside; min margin {cdf.min_margin_mm.min():.1f} mm",
                 f"0 voxels ({len(cdf)} patients)")
        # --- training path == inference path ---
        pid0 = dev[0]
        d = load_case(pid0, purpose="qc")
        codes = tuple(str(c) for c in d["axis_codes"])
        x_train, _ = preprocess_ct(d["image_hu"].astype(np.float32), d["spacing"], codes)
        # inference path: as for the hidden test — int16 array in canonical layout handed over with canonical codes
        d2 = load_case(pid0, CANONICAL, purpose="qc")
        x_inf, _ = preprocess_ct(d2["image_hu"], d2["spacing"], CANONICAL)
        g4.check("training-path and inference-path preprocessing identical", float(np.abs(x_train - x_inf).max()) == 0,
                 f"max |Δ| = {float(np.abs(x_train - x_inf).max())}", "0")
        g4.write()
        # worst-3 overlay
        worst = rtdf.nsmallest(3, "dice_roundtrip").PatientID.tolist()
        fig, axs = plt.subplots(3, 3, figsize=(9, 9))
        for r, pid in enumerate(worst):
            d = load_case(pid, CANONICAL, purpose="qc")
            gm, _ = compute_mapping(d["image_hu"].astype(np.float32), d["spacing"], CANONICAL)
            back = (restore_to_grid(forward_label(d["lung"], gm).astype(np.float32), gm) >= 0.5).astype(np.uint8)
            three_plane(axs[r], d["image_hu"], CANONICAL, d["spacing"], masks=[(d["lung"], "lime"), (back, "red")],
                        title=f"{pid} RT-Dice {dice_binary(back, d['lung']):.4f}")
        fig.suptitle("G4 round trip, worst 3: original (green) vs restored-from-model-grid (red)", fontsize=9)
        savefig(fig, "preprocessing/g4_worst3_roundtrip.png")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(range(len(rtdf)), rtdf.sort_values("dice_roundtrip").dice_roundtrip, color="C0")
        ax.set_ylim(min(0.97, rtdf.dice_roundtrip.min() - 0.002), 1.0); ax.set_xlabel("development patient (sorted)")
        ax.set_ylabel("round-trip Dice"); ax.set_title(f"Preprocessing resolution ceiling at {CONFIG['TARGET_SPACING']} mm")
        savefig(fig, "preprocessing/g4_resolution_ceiling.png")
        log_decision("D-SPACING", 4, "Target spacing", "1.5×1.5×3 mm; 2×2×3 mm; native",
                     f"G4 round-trip Dice mean {rtdf.dice_roundtrip.mean():.4f} min {rtdf.dice_roundtrip.min():.4f}; "
                     "MPS conv3d cost ∝ voxels (benchmark)",
                     "≈2.0×2.0×3.0 mm (exact zoom n_in/n_out)", "Ceiling ≥ 0.99 at a voxel count the M4 can train in time.")
        log_decision("D-CROP", 4, "Crop rule", "none; lung-based (label → not allowed); body bbox",
                     f"0 lung voxels cut in {len(cdf)} patients; min margin {cdf.min_margin_mm.min():.1f} mm",
                     "body (>−500 HU) bounding box + 10 mm", "Input-only, runs on unlabeled CT.")
        log_decision("D-HUCLIP", 4, "HU clipping", "none; [−1024, 3071]; [−1024, 1000]",
                     "hidden release min −1024 / max 1000 in all 10 cases", "clip to [−1024, 1000] before windowing",
                     "Matches the test release; irrelevant inside the [−1000, 400] window except for padding values.")
        log_decision("D-WINDOW", 4, "Intensity window", "[−1000, 300] (L10 training notebook); [−1000, 400] (L10 viewer)",
                     "Lab L10", "[−1000, 400] HU → [0, 1]", "Covers lung parenchyma to soft tissue; fixed physical scale.")

        # --- split ---
        if not SPLIT_FILE.exists():
            SPLIT_FILE.write_text(json.dumps(make_split(CONFIG["SEED"]), indent=2))
        split = json.loads(SPLIT_FILE.read_text())
        g5 = Gate("G5")
        sets = [set(split[k]) for k in ("train", "validation", "internal_test")]
        overlap = len(sets[0] & sets[1]) + len(sets[0] & sets[2]) + len(sets[1] & sets[2])
        g5.check("zero patient overlap", overlap == 0, overlap, "0")
        g5.check("every partition contains all 3 sites",
                 all({site_of(p) for p in s} == {"S1", "S2", "S3"} for s in sets), "S1,S2,S3 in each", "all")
        g5.check("sizes 27 / 9 / 24 with 3 validation patients per site",
                 [len(s) for s in sets] == [27, 9, 24] and all(sum(site_of(p) == st for p in split["validation"]) == 3
                                                               for st in ("S1", "S2", "S3")),
                 str([len(s) for s in sets]), "[27, 9, 24]")
        try:
            if FROZEN_RECIPE.exists():
                guard_ok = True
            else:
                _guard_internal_test(split["internal_test"][0], "eval"); guard_ok = False
        except PermissionError:
            guard_ok = True
        g5.check("internal-test guard raises before freezing", guard_ok, guard_ok, "PermissionError")
        g5.check("👤 split approved by the student", approved("APPROVAL-G5"), approved("APPROVAL-G5"),
                 "decision-log row APPROVAL-G5", critical=False)
        g5.write()
        print(json.dumps({k: v for k, v in split.items() if k != "internal_test"}, indent=1))
        log_decision("D-SPLIT", 4, "Patient split", "5-fold CV (time budget); random 27/9; site-stratified 27/9",
                     f"seed {CONFIG['SEED']}; val={split['validation']}", "site-stratified 27 train / 9 val; "
                     "24 LCTSC-Test internal test", "Assignment: designated training cases; site balance in validation.")

        # --- augmentation gallery ---
        c = prep_case(dev[0] if MODE == "smoke" else split["train"][0], (128, 128, 64), "train")
        rng = np.random.default_rng(0)
        fig, axs = plt.subplots(2, 4, figsize=(12, 6))
        centre = np.argwhere(c["y"]).mean(0).astype(int)
        for j in range(4):
            if j == 0:
                xp, yp = crop_patch(c["x"], c["y"], centre, (128, 128, 64))
            else:
                saved = dict(AUG); AUG.update(p_rot=1.0, p_scale=1.0, p_noise=1.0, p_contrast=1.0, p_offset=1.0)
                xp, yp = augment_patch(c["x"], c["y"], centre, (128, 128, 64), c["mapping"].effective_spacing, rng)
                AUG.clear(); AUG.update(saved)
            k = xp.shape[2] // 2
            axs[0, j].imshow(xp[:, :, k].T, cmap="gray", vmin=0, vmax=1)
            axs[0, j].contour(yp[:, :, k].T, levels=[0.5], colors="lime", linewidths=0.7)
            axs[1, j].imshow(xp[:, xp.shape[1] // 2, :].T, cmap="gray", vmin=0, vmax=1, origin="lower",
                             aspect=c["mapping"].effective_spacing[2] / c["mapping"].effective_spacing[0])
            axs[1, j].contour(yp[:, yp.shape[1] // 2, :].T, levels=[0.5], colors="lime", linewidths=0.7)
            axs[0, j].set_title("original" if j == 0 else f"augmented #{j}", fontsize=8)
            for a in axs[:, j]:
                a.set_xticks([]); a.set_yticks([])
        fig.suptitle("Augmentation gallery (all transforms forced on): axial (top) and coronal (bottom); "
                     "mask contour follows the image", fontsize=9)
        savefig(fig, "augmentation/augmentation_gallery.png")
        log_decision("D-AUG", 4, "Augmentation set", "none; spatial only; + intensity; + LR mirroring (rejected)",
                     "Lab L09; gallery figures/augmentation/augmentation_gallery.png",
                     json.dumps(AUG), "Physically plausible: positioning, body size, noise, calibration drift; "
                                      "no mirroring (situs inversus).")

# %% [markdown]
# **Interpretation (G4).** The round-trip Dice is the *best achievable* Dice of a perfect model working on the 2 mm
# grid: errors come only from partial-volume at the boundary. The phantom with unusual source codes proves that crop,
# resampling, padding and reorientation are inverted exactly (no flips/permutations), and the crop never removes lung.

# %% [markdown]
# ## 12 3D U-Net
#
# **WHAT.** A 4-level residual 3D U-Net (Çiçek et al. 2016; residual blocks as in the Lab L11 notebook), random
# (Kaiming) initialisation.
#
# **WHY.** The encoder aggregates context (where am I in the thorax?), the decoder restores resolution, and skip
# connections carry the fine boundary information lost by downsampling. Residual shortcuts ease optimisation of a deep
# network trained from scratch. **InstanceNorm** instead of BatchNorm: with batches of 1–2 patches, batch statistics
# are extremely noisy and differ between training and inference; InstanceNorm normalises each patch's own feature maps.
#
# **HOW.** Block = 2 × [Conv3d 3³ → InstanceNorm3d(affine) → LeakyReLU(0.01)] + 1×1×1 projection shortcut;
# downsampling by stride-2 convolution; upsampling by ConvTranspose3d (k = 2, s = 2; passed the MPS smoke test);
# concatenation skips; 1×1×1 conv → 1 logit (sigmoid applied in the loss/inference, Lab L11).

# %%
class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1); self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1); self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.skip = nn.Conv3d(cin, cout, 1, stride)

    def forward(self, x):
        h = F.leaky_relu(self.n1(self.c1(x)), 0.01)
        h = self.n2(self.c2(h))
        return F.leaky_relu(h + self.skip(x), 0.01)


class ResUNet3D(nn.Module):
    def __init__(self, base: int = 16, levels: int = 4, cap: int = 256):
        super().__init__()
        ch = [min(base * 2 ** i, cap) for i in range(levels)]
        self.ch = ch
        self.enc = nn.ModuleList([ResBlock(1 if i == 0 else ch[i - 1], ch[i], 1 if i == 0 else 2) for i in range(levels)])
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i], ch[i - 1], 2, 2) for i in range(levels - 1, 0, -1)])
        self.dec = nn.ModuleList([ResBlock(2 * ch[i - 1], ch[i - 1]) for i in range(levels - 1, 0, -1)])
        self.head = nn.Conv3d(ch[0], 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)):
                nn.init.kaiming_normal_(m.weight, a=0.01, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x); skips.append(x)
        skips.pop()
        for u, d in zip(self.up, self.dec):
            x = d(torch.cat([u(x), skips.pop()], 1))
        return self.head(x)


def receptive_field(levels: int) -> int:
    """Theoretical receptive field (voxels per axis) of ResUNet3D (3³ convs, stride-2 down, k2s2 up)."""
    rf, jump = 1, 1
    for i in range(levels):
        if i > 0:
            rf += 2 * jump; jump *= 2          # strided conv 3³
            rf += 2 * jump                     # second conv
        else:
            rf += 2 * jump + 2 * jump
    for i in range(levels - 1):
        rf += jump // 2; jump //= 2            # transposed conv k=2
        rf += 4 * jump                         # two 3³ convs
    return rf


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

# %% [markdown]
# ## 13 Initialisation, shapes, MPS benchmark, overfit test (→ G6)
#
# **WHAT.** Shape tests, parameter count, receptive field (voxels and mm), a memory/time benchmark grid on MPS, and a
# one-patient overfit experiment.
#
# **WHY.** On a 24 GB unified-memory laptop shared with macOS, the patch/batch/width choice is a measurement, not a
# guess. 3D convolution on MPS is the bottleneck (≈ 0.6 s fwd+bwd for one 16-channel 3³ layer on 2 × 128×128×64 —
# measured in a scratch test), so the voxel count per iteration decides how many iterations fit the time budget.
# The overfit test proves the *pipeline is learnable* (labels aligned, loss correct, optimiser working), not that the
# model generalises.
#
# **HOW.** For each configuration: 3 warm-up + 20 timed iterations of forward + backward + AdamW step with
# `torch.mps.synchronize()` before each timestamp; `current_allocated_memory` and `driver_allocated_memory` sampled
# after forward, backward and step (MPS has no peak counter → peak = max of the samples). Selection rule: peak driver
# memory ≤ 12 GB − 20 % headroom, and at least 12 000 training patches seen within the training budget; then the largest
# physical field of view; then batch 2 over 1.

# %%
BENCH_GRID = [(1, (96, 96, 48), 16), (2, (96, 96, 48), 16), (1, (128, 128, 64), 16), (2, (128, 128, 64), 16),
              (1, (160, 160, 64), 16), (2, (160, 160, 64), 16), (1, (128, 128, 64), 24)]
TRAIN_BUDGET_H = TRAIN_HOURS if TRAIN_HOURS > 0 else 6.0     # student: submission tomorrow → overnight ≈ 6 h
MEM_BUDGET_GB = 12.0
MIN_PATCHES = 12000


def bench_config(bs: int, patch: Sequence[int], base: int, levels: int = 4, n_timed: int = 20) -> Dict[str, Any]:
    row = dict(config_id=f"b{bs}_p{'x'.join(map(str, patch))}_c{base}_l{levels}", batch=bs, patch=str(tuple(patch)),
               base_channels=base, levels=levels)
    try:
        torch.mps.empty_cache()
        m = ResUNet3D(base, levels).to(DEVICE); opt = torch.optim.AdamW(m.parameters(), 1e-3)
        row["params"] = n_params(m)
        x = torch.rand(bs, 1, *patch, device=DEVICE); y = (torch.rand_like(x) > 0.5).float()
        ts, mem = [], {k: 0.0 for k in ("cur_fwd", "cur_bwd", "cur_opt", "drv_fwd", "drv_bwd", "drv_opt")}
        for it in range(3 + n_timed):
            torch.mps.synchronize(); t0 = time.time()
            out = m(x); loss = F.binary_cross_entropy_with_logits(out, y)
            torch.mps.synchronize()
            mem["cur_fwd"] = max(mem["cur_fwd"], torch.mps.current_allocated_memory()); mem["drv_fwd"] = max(
                mem["drv_fwd"], torch.mps.driver_allocated_memory())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.mps.synchronize()
            mem["cur_bwd"] = max(mem["cur_bwd"], torch.mps.current_allocated_memory()); mem["drv_bwd"] = max(
                mem["drv_bwd"], torch.mps.driver_allocated_memory())
            opt.step(); torch.mps.synchronize()
            mem["cur_opt"] = max(mem["cur_opt"], torch.mps.current_allocated_memory()); mem["drv_opt"] = max(
                mem["drv_opt"], torch.mps.driver_allocated_memory())
            if it >= 3:
                ts.append(time.time() - t0)
        q = np.percentile(ts, [25, 50, 75])
        row.update(t_iter_median_s=float(q[1]), t_iter_iqr_s=float(q[2] - q[0]),
                   cur_alloc_fwd_GB=mem["cur_fwd"] / 1e9, cur_alloc_bwd_GB=mem["cur_bwd"] / 1e9,
                   cur_alloc_opt_GB=mem["cur_opt"] / 1e9, driver_alloc_fwd_GB=mem["drv_fwd"] / 1e9,
                   driver_alloc_bwd_GB=mem["drv_bwd"] / 1e9, driver_alloc_opt_GB=mem["drv_opt"] / 1e9,
                   peak_GB=max(mem["drv_fwd"], mem["drv_bwd"], mem["drv_opt"]) / 1e9, status="OK")
        del m, opt, x, y, out, loss
    except RuntimeError as e:
        row.update(status=f"FAILED/OOM: {str(e)[:120]}")
    torch.mps.empty_cache()
    return row


# %% [markdown]
# ## 14 Losses & metrics
#
# **WHAT.** Training loss $\mathcal L = 0.5\,(1 - \text{SoftDice}_\varepsilon) + 0.5\,\text{BCE}$ (ε = 1e-5, batch-level),
# and evaluation metrics in NumPy/SciPy: Dice (assignment rules), sensitivity, precision, volumetric similarity,
# HD95 and ASSD in mm.
#
# **WHY.** Soft Dice (Lab L11) directly optimises overlap and is insensitive to the large background fraction; BCE gives
# well-behaved per-voxel gradients early in training when the soft Dice is flat. The *evaluation* Dice is different:
# binarised, no ε, once per patient on the full delivered grid, averaged over patients (the worked example: 1 and 0 →
# 0.5, while pooling voxels would give 200/210 ≈ 0.952 and hide the failure). Dice measures overlap only; HD95/ASSD
# measure boundary distance (Taha & Hanbury 2015 recommend combining overlap and distance metrics).
#
# **HOW.** Surface = mask ∧ ¬erosion(mask, 6-connectivity). Distances via `distance_transform_edt` with the spacing in
# array-axis order. **HD95 convention:** max(P95 d(∂P→∂G), P95 d(∂G→∂P)). **ASSD:** (Σd(∂P→∂G) + Σd(∂G→∂P)) /
# (|∂P| + |∂G|). Undefined values (empty mask/surface) are NaN with a reason flag, never replaced by a number.
# Unit tests with known answers run here and in `tests/test_metrics.py`.

# %% tags=["metrics"]
def soft_dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.5, beta: float = 0.5,
                       eps: float = 1e-5) -> torch.Tensor:
    p = torch.sigmoid(logits)
    inter = (p * target).sum()
    soft_dice = (2 * inter + eps) / (p.sum() + target.sum() + eps)
    return alpha * (1 - soft_dice) + beta * F.binary_cross_entropy_with_logits(logits, target)


def _surface(m: np.ndarray) -> np.ndarray:
    st = ndi.generate_binary_structure(3, 1)
    return m & ~ndi.binary_erosion(m, structure=st, border_value=0)


def surface_distances(p: np.ndarray, g: np.ndarray, spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Directed surface distances (mm) ∂P→∂G and ∂G→∂P, computed inside the bounding box of P∪G (+2 voxels)."""
    u = p | g
    pts = np.argwhere(u)
    lo = np.maximum(pts.min(0) - 2, 0); hi = np.minimum(pts.max(0) + 3, u.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sp_, sg_ = _surface(p[sl]), _surface(g[sl])
    dt_g = ndi.distance_transform_edt(~sg_, sampling=spacing)
    dt_p = ndi.distance_transform_edt(~sp_, sampling=spacing)
    return dt_g[sp_], dt_p[sg_]


def seg_metrics(pred: np.ndarray, ref: np.ndarray, spacing: Sequence[float], with_distances: bool = True) -> Dict[str, Any]:
    """Per-patient metrics on one grid. NaN + flag when undefined."""
    p = pred.astype(bool); g = ref.astype(bool)
    tp = int((p & g).sum()); fp = int((p & ~g).sum()); fn = int((~p & g).sum())
    out: Dict[str, Any] = dict(dice=dice_binary(p, g), tp=tp, fp=fp, fn=fn, flags="")
    flags = []
    out["sensitivity"] = tp / (tp + fn) if (tp + fn) else np.nan
    if not (tp + fn):
        flags.append("sens_undef_G_empty")
    out["precision"] = tp / (tp + fp) if (tp + fp) else np.nan
    if not (tp + fp):
        flags.append("prec_undef_P_empty")
    den = 2 * tp + fp + fn
    out["vs"] = 1 - abs(fn - fp) / den if den else np.nan
    if not den:
        flags.append("vs_undef_both_empty")
    out["hd95_mm"] = out["assd_mm"] = out["hd_mm"] = np.nan
    if with_distances:
        if p.any() and g.any():
            dpg, dgp = surface_distances(p, g, spacing)
            out["hd95_mm"] = float(max(np.percentile(dpg, 95), np.percentile(dgp, 95)))
            out["hd_mm"] = float(max(dpg.max(), dgp.max()))
            out["assd_mm"] = float((dpg.sum() + dgp.sum()) / (len(dpg) + len(dgp)))
        else:
            flags.append("distance_undef_empty_mask")
    out["flags"] = ";".join(flags)
    return out


def run_metric_tests() -> List[Tuple[str, bool, str]]:
    """Known-answer tests (also executed by pytest)."""
    res = []
    # worked example of the assignment
    A = np.zeros((10, 10, 10), bool); A[:5, :4, :5] = True            # 100 voxels
    B = np.zeros((10, 10, 10), bool); B[0, :2, :5] = True              # 10 voxels
    dA, dB = dice_binary(A, A), dice_binary(np.zeros_like(B), B)
    res.append(("worked example mean = 0.5", abs((dA + dB) / 2 - 0.5) < 1e-12, f"{(dA + dB) / 2}"))
    pooled = 2 * (100 + 0) / (100 + 100 + 0 + 10)
    res.append(("worked example pooled = 200/210", abs(pooled - 200 / 210) < 1e-12, f"{pooled:.4f}"))
    E = np.zeros((5, 5, 5), bool)
    res.append(("empty vs empty = 1", dice_binary(E, E) == 1.0, ""))
    res.append(("empty vs non-empty = 0", dice_binary(E, B[:5, :5, :5] | True) == 0.0, ""))
    m = seg_metrics(E, E, (1, 1, 1))
    res.append(("empty metrics undefined → NaN", np.isnan(m["sensitivity"]) and np.isnan(m["hd95_mm"]) and
                np.isnan(m["vs"]), m["flags"]))
    # half-overlapping boxes
    P = np.zeros((30, 10, 10), bool); P[0:10] = True
    G = np.zeros((30, 10, 10), bool); G[5:15] = True
    res.append(("half-overlapping boxes Dice = 0.5", abs(dice_binary(P, G) - 0.5) < 1e-12, f"{dice_binary(P, G)}"))
    # shifted cube: Hausdorff = k × spacing along the shift axis
    sp = (0.7, 1.3, 2.5)
    for ax in range(3):
        P = np.zeros((40, 40, 40), bool); P[10:22, 10:22, 10:22] = True
        G = np.roll(P, 3, axis=ax)
        m = seg_metrics(P, G, sp)
        res.append((f"cube shifted 3 vox on axis {ax}: HD = {3 * sp[ax]} mm", abs(m["hd_mm"] - 3 * sp[ax]) < 1e-9,
                    f"HD {m['hd_mm']:.4f}, HD95 {m['hd95_mm']:.4f}"))
    # concentric spheres, anisotropic spacing
    sp = (1.0, 1.0, 2.0)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * s for n, s in zip((80, 80, 40), sp)], indexing="ij")
    c = [40.0, 40.0, 40.0]
    r = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    P, G = r <= 20, r <= 26
    m = seg_metrics(P, G, sp)
    diag = float(np.linalg.norm(sp))
    res.append(("concentric spheres r=20/26 mm: HD95, ASSD ≈ 6 mm (± voxel diagonal)",
                abs(m["hd95_mm"] - 6) <= diag and abs(m["assd_mm"] - 6) <= diag,
                f"HD95 {m['hd95_mm']:.3f}, ASSD {m['assd_mm']:.3f}, diag {diag:.3f}"))
    return res


# %%
with Section("12-14", "Model, benchmark, overfit test, metrics (G6)", phase=5,
             requires=["G4", "G5"], approvals=["APPROVAL-G5"]) as S:
    if S.active:
        g6 = Gate("G6")
        smoke = pd.read_csv(RESULTS / "device_smoke_test.csv")
        g6.check("every required operator OK on MPS", bool((smoke.status == "OK").all()),
                 f"{int((smoke.status == 'OK').sum())}/{len(smoke)} OK", "all OK or replaced")
        # shapes
        m = ResUNet3D(16, 4).to(DEVICE)
        shapes_ok = True
        for shp in ((1, 1, 64, 64, 32), (2, 1, 96, 96, 48)):
            o = m(torch.zeros(shp, device=DEVICE))
            shapes_ok &= tuple(o.shape) == shp
        feat = []
        h = torch.zeros(1, 1, 128, 128, 64, device=DEVICE)
        for e in m.enc:
            h = e(h); feat.append(tuple(h.shape[1:]))
        o.sum().backward()
        g6.check("forward/backward shape tests", shapes_ok, str(feat), "output shape == input shape")
        rf = receptive_field(4)
        print(f"params {n_params(m):,}; feature maps per level {feat}; receptive field {rf} vox = "
              f"{tuple(rf * s for s in CONFIG['TARGET_SPACING'])} mm")
        del m, o, h; torch.mps.empty_cache()
        # metrics
        mt = run_metric_tests()
        for name, ok, detail in mt:
            print(("PASS " if ok else "FAIL ") + name, detail)
        g6.check("metric unit tests", all(ok for _, ok, _ in mt), f"{sum(ok for _, ok, _ in mt)}/{len(mt)}", "all pass")
        # benchmark
        bfile = RESULTS / "mps_benchmark.csv"
        if MODE == "full":
            if bfile.exists():
                bench = pd.read_csv(bfile)
            else:
                rows = []
                for bs, patch, base in BENCH_GRID:
                    r = bench_config(bs, patch, base); rows.append(r); print(r)
                    pd.DataFrame(rows).to_csv(bfile, index=False)
                bench = pd.DataFrame(rows)
            ok = bench[bench.status == "OK"].copy()
            ok["patch_t"] = ok["patch"].apply(eval)
            ok["fov_cm3"] = ok["patch_t"].apply(lambda p: np.prod(np.asarray(p) * np.asarray(CONFIG["TARGET_SPACING"])) / 1e3)
            ok["patches_in_budget"] = (TRAIN_BUDGET_H * 3600 * 0.85 / ok.t_iter_median_s * ok.batch).astype(int)
            feas = ok[(ok.peak_GB <= MEM_BUDGET_GB * 0.8) & (ok.patches_in_budget >= MIN_PATCHES) & (ok.base_channels == 16)]
            print(ok[["config_id", "t_iter_median_s", "peak_GB", "fov_cm3", "patches_in_budget"]].to_string(index=False))
            sel = feas.sort_values(["fov_cm3", "batch"], ascending=False).iloc[0]
            SELECTED = dict(batch=int(sel.batch), patch=list(sel.patch_t), base=int(sel.base_channels), levels=4,
                            t_iter_s=float(sel.t_iter_median_s), peak_GB=float(sel.peak_GB))
            (RESULTS / "selected_config.json").write_text(json.dumps(SELECTED, indent=2))
            g6.check("benchmark present; selected configuration within budget with ≥ 20 % headroom",
                     SELECTED["peak_GB"] <= MEM_BUDGET_GB * 0.8, f"{sel.config_id}: {sel.peak_GB:.2f} GB, "
                     f"{sel.t_iter_median_s:.2f} s/it", f"≤ {MEM_BUDGET_GB * 0.8:.1f} GB")
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for b, mk in ((1, "o"), (2, "s")):
                q = ok[ok.batch == b]
                ax.scatter(q.peak_GB, q.t_iter_median_s, marker=mk, label=f"batch {b}")
                for _, r in q.iterrows():
                    ax.annotate(f"{r.patch_t} c{r.base_channels}", (r.peak_GB, r.t_iter_median_s), fontsize=6)
            ax.axvline(MEM_BUDGET_GB * 0.8, color="r", ls="--", label="memory limit (12 GB − 20 %)")
            ax.set_xlabel("peak driver memory (GB)"); ax.set_ylabel("median s / iteration (fwd+bwd+step)")
            ax.set_title("MPS benchmark (Apple M4)"); ax.legend(fontsize=7)
            savefig(fig, "model/mps_benchmark.png")
            # sliding-window inference benchmark on a synthetic hidden-test-sized volume
            x_syn = np.random.default_rng(0).random((512, 512, 134)).astype(np.float32)
            gm_syn_shape = tuple(int(np.ceil(np.round(n * s / t) / 16) * 16) for n, s, t in
                                 zip((380, 300, 134), (0.977, 0.977, 3.0), CONFIG["TARGET_SPACING"]))
            msel = ResUNet3D(SELECTED["base"], 4).to(DEVICE)
            xs = np.random.default_rng(0).random(tuple(max(a, b) for a, b in zip(gm_syn_shape, SELECTED["patch"]))).astype(np.float32)
            t0 = time.time(); sliding_window_predict(msel, xs, SELECTED["patch"]); t_inf = time.time() - t0
            print(f"sliding-window inference on model-grid volume {xs.shape}: {t_inf:.1f} s, "
                  f"driver memory {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
            SELECTED["t_val_case_s"] = t_inf
            (RESULTS / "selected_config.json").write_text(json.dumps(SELECTED, indent=2))
            del msel, x_syn; torch.mps.empty_cache()
        else:
            g6.skip("benchmark present; selected configuration within budget", "", "SKIPPED (smoke)")
            SELECTED = json.loads((RESULTS / "selected_config.json").read_text())
        # overfit experiment: one training patient, no augmentation, fixed patches
        split = json.loads(SPLIT_FILE.read_text())
        pid = split["train"][0] if MODE == "full" else smoke_subset(split)[0]
        c = prep_case(pid, SELECTED["patch"], "train")
        rng = np.random.default_rng(1)
        smp = PatchSampler([c], SELECTED["patch"], 0.5, augment=False, seed=1)
        fixed = [batch_from(smp, SELECTED["batch"]) for _ in range(8)]
        seed_everything(CONFIG["SEED"])
        m = ResUNet3D(SELECTED["base"], 4).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-5)
        n_it = 250 if MODE == "full" else 5
        hist = []
        t0 = time.time()
        for it in range(n_it):
            m.train()
            xb, yb = fixed[it % len(fixed)]
            loss = soft_dice_bce_loss(m(xb.to(DEVICE)), yb.to(DEVICE))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            if (it + 1) % 50 == 0 or it == n_it - 1:
                prob = sliding_window_predict(m, c["x"], SELECTED["patch"])
                d = load_case(pid, purpose="train")
                pred = restore_to_grid(prob, c["mapping"]) >= 0.5
                dsc = dice_binary(pred, d["lung"])
                hist.append(dict(iteration=it + 1, loss=float(loss), full_volume_dice=dsc))
                print(f"overfit it {it + 1}: loss {float(loss):.4f}  full-volume Dice {dsc:.4f}  ({time.time() - t0:.0f} s)")
        ov = pd.DataFrame(hist); ov.to_csv(RESULTS / f"overfit_{MODE}.csv", index=False)
        final_dice = float(ov.full_volume_dice.iloc[-1])
        g6.check("overfit experiment: full-volume Dice > 0.95 (diagnostic target)", final_dice > 0.95,
                 f"{final_dice:.4f} after {n_it} it", "> 0.95", critical=False)
        d = load_case(pid, CANONICAL, purpose="train")
        pred_c = reorient(pred.astype(np.uint8), tuple(str(c_) for c_ in load_case(pid, purpose="train")["axis_codes"]),
                          CANONICAL)
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))
        three_plane(axs, d["image_hu"], CANONICAL, d["spacing"], masks=[(d["lung"], "lime"), (pred_c, "red")],
                    title=f"overfit {pid}")
        savefig(fig, "model/overfit_overlay.png")
        del m, opt; torch.mps.empty_cache()
        # time estimate
        t_iter = SELECTED["t_iter_s"]
        it_per_epoch = 200
        t_val = 9 * (SELECTED.get("t_val_case_s", 10) + 4)
        budget_s = TRAIN_BUDGET_H * 3600
        val_every = 2
        n_epochs = int(budget_s // (it_per_epoch * t_iter + t_val / val_every + 3))
        PLAN = dict(budget_h=TRAIN_BUDGET_H, t_iter_s=t_iter, iters_per_epoch=it_per_epoch, epochs=n_epochs,
                    val_every=val_every, t_val_s=t_val, est_total_h=(n_epochs * (it_per_epoch * t_iter + 3) +
                                                                     n_epochs / val_every * t_val) / 3600)
        (RESULTS / "training_plan.json").write_text(json.dumps(PLAN, indent=2))
        print("training plan:", PLAN)
        g6.check("👤 training-time estimate presented and budget approved", approved("APPROVAL-G6"),
                 f"{PLAN['epochs']} epochs × {it_per_epoch} it ≈ {PLAN['est_total_h']:.2f} h", "APPROVAL-G6 row",
                 critical=False)
        g6.write()
        log_decision("D-ARCH", 5, "Architecture and patch", "BENCH_GRID (results/mps_benchmark.csv)",
                     f"selected {SELECTED}", f"ResUNet3D base {SELECTED['base']}, 4 levels, patch {SELECTED['patch']}, "
                     f"batch {SELECTED['batch']}", "Largest FOV meeting memory headroom and ≥12k patches in budget.")
        log_decision("D-LOSS", 5, "Loss", "Dice only (L11); BCE only; Dice+BCE", "Lab L11; standard practice",
                     "0.5·(1−SoftDice_ε=1e-5, batch-level) + 0.5·BCEWithLogits", "Dice for overlap, BCE for stable gradients.")

# %% [markdown]
# ## 15 Training configuration
#
# **WHAT.** AdamW (lr 1e-3, weight decay 1e-5), linear warm-up (300 it) then cosine decay to 1e-5, gradient clipping
# (norm 1.0), float32, fixed iterations per epoch, checkpoint every epoch, full validation every `val_every` epochs.
#
# **WHY.** From-scratch training of a normalised U-Net tolerates lr 1e-3; warm-up avoids early instability of Adam's
# second-moment estimates; cosine decay replaces Lab L11's ReduceLROnPlateau because the budget is a fixed number of
# iterations (a plateau scheduler would react to noisy n = 9 validation Dice). float32 because autocast gave no speed-up
# on MPS in the scratch test.
#
# **HOW.** The number of epochs is derived from the approved time budget and the measured iteration time:
# $T = N_\text{iter} t_\text{iter} + N_\text{val} t_\text{val} + N_\text{ckpt} t_\text{ckpt}$.
# Checkpoint selection: **mean validation Dice only** (on the 9 validation patients, original LCTSC grid).

# %%
def lr_at(it: int, total: int, base: float = 1e-3, warm: int = 300, final: float = 1e-5) -> float:
    if it < warm:
        return base * (it + 1) / warm
    t = (it - warm) / max(1, total - warm)
    return final + 0.5 * (base - final) * (1 + math.cos(math.pi * min(t, 1.0)))


def validate(model: nn.Module, val_cases: List[Dict[str, Any]], patch: Sequence[int], purpose: str = "eval",
             thr: float = 0.5, return_probs: bool = False) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Full-volume sliding window → restore to the original LCTSC grid → hard Dice per patient."""
    rows, probs = [], {}
    for c in val_cases:
        prob_model = sliding_window_predict(model, c["x"], patch)
        prob = restore_to_grid(prob_model, c["mapping"])
        d = load_case(c["pid"], purpose=purpose)
        pred = prob >= thr
        rows.append(dict(PatientID=c["pid"], site=site_of(c["pid"]), dice=dice_binary(pred, d["lung"])))
        if return_probs:
            probs[c["pid"]] = prob
    return pd.DataFrame(rows), probs


CKPT_DIR = WORK / "checkpoints" / MODE
CKPT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 16 Training
#
# **WHAT.** The training loop with resume support, per-epoch log `work/runs/<mode>_epochs.csv`, checkpoints
# `last.pt` (every epoch) and `best.pt` (highest mean validation Dice).
#
# **WHY.** Long jobs on a laptop can be interrupted (sleep, crash): resuming from `last.pt` restores model, optimiser,
# iteration counter and RNG state. Run under `caffeinate -i`.
#
# **HOW.** Each iteration: sample `batch` patches (50 % lung-centred) with augmentation → forward → loss → backward →
# clip → AdamW step with the scheduled lr. Every `val_every` epochs: Dice on the 9 validation patients.

# %%
with Section("16", "Training", phase=6, requires=["G6"], approvals=["APPROVAL-G6"]) as S:
    if S.active:
        split = json.loads(SPLIT_FILE.read_text())
        SELECTED = json.loads((RESULTS / "selected_config.json").read_text())
        PLAN = json.loads((RESULTS / "training_plan.json").read_text())
        patch, bs = tuple(SELECTED["patch"]), SELECTED["batch"]
        if MODE == "full":
            train_ids, val_ids = split["train"], split["validation"]
            epochs, ipe, val_every = PLAN["epochs"], PLAN["iters_per_epoch"], PLAN["val_every"]
        else:
            sub = smoke_subset(split); train_ids, val_ids = sub[:4], sub[4:]
            epochs, ipe, val_every = 2, 5, 1
        t0 = time.time()
        train_cases = [prep_case(p, patch, "train") for p in train_ids]
        val_cases = [prep_case(p, patch, "eval") for p in val_ids]
        cache_gb = sum(c["x"].nbytes + c["y"].nbytes for c in train_cases + val_cases) / 1e9
        print(f"RAM cache: {len(train_cases)} train + {len(val_cases)} val volumes, {cache_gb:.2f} GB, "
              f"built in {time.time() - t0:.0f} s")
        total_it = epochs * ipe
        seed_everything(CONFIG["SEED"])
        model = ResUNet3D(SELECTED["base"], 4).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-5)
        sampler = PatchSampler(train_cases, patch, fg_prob=0.5, augment=True, seed=CONFIG["SEED"])
        start_epoch, best = 0, -1.0
        log_f = WORK / "runs" / f"{MODE}_epochs.csv"
        if (CKPT_DIR / "last.pt").exists():
            ck = torch.load(CKPT_DIR / "last.pt", map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            start_epoch, best = ck["epoch"] + 1, ck["best"]
            sampler.rng.bit_generator.state = ck["rng"]
            print(f"resumed from epoch {ck['epoch']} (best {best:.4f})")
        log = pd.read_csv(log_f).to_dict("records") if (log_f.exists() and start_epoch > 0) else []
        for ep in range(start_epoch, epochs):
            model.train(); te = time.time(); losses = []
            for i in range(ipe):
                it = ep * ipe + i
                for gparam in opt.param_groups:
                    gparam["lr"] = lr_at(it, total_it)
                xb, yb = batch_from(sampler, bs)
                loss = soft_dice_bce_loss(model(xb.to(DEVICE)), yb.to(DEVICE))
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                losses.append(float(loss))
            row = dict(epoch=ep, iteration=(ep + 1) * ipe, train_loss=float(np.mean(losses)),
                       lr=opt.param_groups[0]["lr"], train_seconds=time.time() - te,
                       mps_driver_GB=torch.mps.driver_allocated_memory() / 1e9)
            if (ep + 1) % val_every == 0 or ep == epochs - 1:
                tv = time.time()
                vdf, _ = validate(model, val_cases, patch)
                row.update(val_dice_mean=vdf.dice.mean(), val_dice_median=vdf.dice.median(), val_dice_min=vdf.dice.min(),
                           val_seconds=time.time() - tv)
                # validation loss on fixed lung-centred patches (no augmentation)
                vs = PatchSampler(val_cases, patch, 0.5, augment=False, seed=123)
                with torch.no_grad():
                    model.eval()
                    vl = [float(soft_dice_bce_loss(model(xb.to(DEVICE)), yb.to(DEVICE)))
                          for xb, yb in (batch_from(vs, bs) for _ in range(6))]
                row["val_loss"] = float(np.mean(vl))
                if row["val_dice_mean"] > best:
                    best = row["val_dice_mean"]
                    torch.save(dict(model=model.state_dict(), epoch=ep, val_dice_mean=best, config=SELECTED),
                               CKPT_DIR / "best.pt")
            log.append(row)
            pd.DataFrame(log).to_csv(log_f, index=False)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), epoch=ep, best=best,
                            rng=sampler.rng.bit_generator.state), CKPT_DIR / "last.pt")
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        print(f"training finished; best mean validation Dice {best:.4f}")

# %% [markdown]
# ## 17 Learning curves
#
# **WHAT.** Training loss, validation loss (fixed non-augmented patches), mean/min validation Dice and learning rate
# versus iteration.
#
# **WHY.** Over-fitting shows as validation loss rising while training loss falls; under-fitting as both still
# decreasing at the end of the budget. The *minimum* validation Dice reveals single-patient failures hidden by the mean.
#
# **HOW.** Read `work/runs/full_epochs.csv`; interpretation in the markdown cell after the figure.

# %%
def postprocess(mask: np.ndarray, keep: int = 2, min_frac: float = 0.01) -> np.ndarray:
    """Keep the `keep` largest 26-connected components, each ≥ min_frac of the predicted volume (input-only)."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return mask.astype(np.uint8)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    order = np.argsort(sizes)[::-1][:keep]
    order = [o for o in order if sizes[o] >= min_frac * sizes.sum()]
    return np.isin(lab, order).astype(np.uint8)


def bootstrap_ci(x: Sequence[float], n: int = 10000, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(df: pd.DataFrame, col: str = "dice") -> Dict[str, float]:
    x = df[col].dropna()
    lo, hi = bootstrap_ci(x)
    return dict(n=len(x), n_undefined=int(df[col].isna().sum()), mean=x.mean(), sd=x.std(ddof=1), median=x.median(),
                q1=x.quantile(0.25), q3=x.quantile(0.75), min=x.min(), max=x.max(), ci95_lo=lo, ci95_hi=hi)


with Section("17", "Learning curves", phase=6, requires=["G6"], approvals=["APPROVAL-G6"]) as S:
    if S.active:
        lg = pd.read_csv(WORK / "runs" / f"{MODE}_epochs.csv")
        fig, axs = plt.subplots(1, 3, figsize=(13, 3.5))
        axs[0].plot(lg.iteration, lg.train_loss, label="train (augmented patches)")
        if "val_loss" in lg:
            v = lg.dropna(subset=["val_loss"]); axs[0].plot(v.iteration, v.val_loss, "o-", label="validation (fixed patches)")
        axs[0].set_xlabel("iteration"); axs[0].set_ylabel("0.5(1−softDice)+0.5 BCE"); axs[0].set_yscale("log")
        axs[0].legend(fontsize=7); axs[0].set_title("Loss")
        v = lg.dropna(subset=["val_dice_mean"])
        axs[1].plot(v.iteration, v.val_dice_mean, "o-", label="mean"); axs[1].plot(v.iteration, v.val_dice_min, "s--",
                                                                                   label="min")
        axs[1].set_xlabel("iteration"); axs[1].set_ylabel("hard Dice (original grid)"); axs[1].legend(fontsize=7)
        axs[1].set_title("Validation Dice (9 patients)")
        axs[2].plot(lg.iteration, lg.lr); axs[2].set_xlabel("iteration"); axs[2].set_ylabel("learning rate")
        axs[2].set_title("Schedule (warm-up + cosine)")
        savefig(fig, "training/learning_curves.png")
        print(lg.tail(5).to_string(index=False))

# %% [markdown]
# ## 18 Patient-level validation
#
# **WHAT.** The selected checkpoint (`best.pt`, highest mean validation Dice) evaluated per validation patient on the
# original LCTSC grid: Dice, sensitivity, precision, volumetric similarity, HD95 and ASSD (mm).
#
# **WHY.** The assignment asks for per-patient Dice with its mean and spread. With n = 9 the bootstrap 95 % CI over
# patients quantifies how much the mean could move with a different validation sample; it is wide by construction.
#
# **HOW.** Sliding window → `restore_to_grid` → threshold 0.5 (validation default before §20) → metrics with the native
# spacing (array-axis order, asserted against the affine).

# %%
def eval_cases(model: nn.Module, cases: List[Dict[str, Any]], patch, thr: float, post: bool, purpose: str,
               keep_probs: bool = False) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    rows, probs = [], {}
    for c in cases:
        prob = restore_to_grid(sliding_window_predict(model, c["x"], patch), c["mapping"])
        d = load_case(c["pid"], purpose=purpose)
        sp = np.asarray(d["spacing"])
        assert np.allclose(np.linalg.norm(d["affine"][:3, :3], axis=0), sp), "spacing not in array-axis order"
        pred = (prob >= thr).astype(np.uint8)
        if post:
            pred = postprocess(pred)
        r = dict(PatientID=c["pid"], site=site_of(c["pid"]), **seg_metrics(pred, d["lung"], sp))
        vox_ml = float(np.prod(sp)) / 1000
        r.update(vol_pred_L=pred.sum() * vox_ml / 1000, vol_ref_L=int(d["lung"].sum()) * vox_ml / 1000)
        rows.append(r)
        if keep_probs:
            probs[c["pid"]] = prob
        print(f"{c['pid']}: Dice {r['dice']:.4f} HD95 {r['hd95_mm']:.2f} mm")
    return pd.DataFrame(rows), probs


def load_model(ckpt: Path) -> nn.Module:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = ResUNet3D(ck["config"]["base"], ck["config"].get("levels", 4)).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def strip_plot(df: pd.DataFrame, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, site in enumerate(("S1", "S2", "S3")):
        q = df[df.site == site]
        ax.scatter(np.full(len(q), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(q)), q.dice, label=site)
    s = summarise(df)
    ax.axhline(s["mean"], color="k", lw=1, label=f"mean {s['mean']:.4f}")
    ax.axhspan(s["ci95_lo"], s["ci95_hi"], color="grey", alpha=0.2, label="bootstrap 95 % CI of mean")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["S1", "S2", "S3"]); ax.set_ylabel("Dice (per patient)")
    ax.set_title(title, fontsize=9); ax.legend(fontsize=7)
    savefig(fig, fname)


VAL_PROBS: Dict[str, np.ndarray] = {}
with Section("18-19", "Validation report and qualitative analysis", phase=6, requires=["G6"],
             approvals=["APPROVAL-G6"]) as S:
    if S.active:
        split = json.loads(SPLIT_FILE.read_text())
        SELECTED = json.loads((RESULTS / "selected_config.json").read_text())
        patch = tuple(SELECTED["patch"])
        val_ids = split["validation"] if MODE == "full" else smoke_subset(split)[4:]
        val_cases = [prep_case(p, patch, "eval") for p in val_ids]
        model = load_model(CKPT_DIR / "best.pt")
        vdf, VAL_PROBS = eval_cases(model, val_cases, patch, 0.5, False, "eval", keep_probs=True)
        vdf.to_csv(RESULTS / ("validation_per_patient.csv" if MODE == "full" else "validation_per_patient_smoke.csv"),
                   index=False)
        summ = {m: summarise(vdf, m) for m in ("dice", "hd95_mm", "assd_mm", "sensitivity", "precision", "vs")}
        print(pd.DataFrame(summ).T.round(4).to_string())
        print(vdf.groupby("site")[["dice", "hd95_mm"]].agg(["mean", "min"]).round(4).to_string())
        pd.DataFrame(summ).T.to_csv(RESULTS / f"validation_summary_{MODE}.csv")
        strip_plot(vdf, "Validation Dice per patient (n = 9, threshold 0.5, no post-processing)",
                   "results/validation_dice_strip.png")
        # qualitative: best / median / worst with FP/FN maps
        order = vdf.sort_values("dice").PatientID.tolist()
        picks = [("worst", order[0]), ("median", order[len(order) // 2]), ("best", order[-1])]
        fig, axs = plt.subplots(3, 3, figsize=(10, 10))
        for r, (lab_, pid) in enumerate(picks):
            d = load_case(pid, CANONICAL, purpose="eval")
            src = tuple(str(c) for c in load_case(pid, purpose="eval")["axis_codes"])
            pred = reorient((VAL_PROBS[pid] >= 0.5).astype(np.uint8), src, CANONICAL)
            fp = (pred > 0) & (d["lung"] == 0); fn = (pred == 0) & (d["lung"] > 0)
            # choose the slice with most errors
            err = (fp | fn)
            lv = [int(np.argmax(err.sum(axis=tuple(a for a in range(3) if a != ax)))) for ax in range(3)]
            three_plane(axs[r], d["image_hu"], CANONICAL, d["spacing"],
                        masks=[(d["lung"], "lime"), (pred, "red"), (fp.astype(np.uint8), "yellow"),
                               (fn.astype(np.uint8), "magenta")], levels=lv,
                        title=f"{lab_} {pid} Dice {vdf.set_index('PatientID').dice[pid]:.4f}")
        fig.suptitle("Validation: reference green, prediction red, FP yellow, FN magenta (slices with most errors)",
                     fontsize=9)
        savefig(fig, "results/validation_best_median_worst.png")

# %% [markdown]
# ## 20 Controlled improvements (ablations) and calibration
#
# **WHAT.** Post-hoc choices that need no retraining, selected on the 9 validation patients only: threshold
# (0.3–0.7) and post-processing (largest 2 components ≥ 1 % of the predicted volume). Calibration: reliability diagram
# and ECE of voxel scores inside the body mask (Guo et al. 2017).
#
# **WHY.** The threshold and post-processing must be frozen *before* the internal and hidden tests (assignment). Guo et
# al. study classification networks; applying their reliability diagram to segmentation voxels is a *check* — a
# sigmoid output is not automatically a calibrated probability, and voxels are not independent samples.
#
# **HOW.** Rule: keep 0.5 unless another threshold improves mean validation Dice by > 0.002; adopt post-processing only
# if it improves the mean without lowering any patient by > 0.005. Retraining ablations (window, augmentation off,
# 1.5 mm spacing, 5-fold CV) did not fit the time budget and are registered as **not run** (never discussed as results).

# %%
with Section("20", "Controlled improvements and calibration", phase=6, requires=["G6"],
             approvals=["APPROVAL-G6"]) as S:
    if S.active:
        split = json.loads(SPLIT_FILE.read_text())
        val_ids = list(VAL_PROBS)
        refs = {p: load_case(p, purpose="eval")["lung"] for p in val_ids}
        rows = []
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
            for post in (False, True):
                ds = []
                for p in val_ids:
                    pr = (VAL_PROBS[p] >= thr).astype(np.uint8)
                    if post:
                        pr = postprocess(pr)
                    ds.append(dice_binary(pr, refs[p]))
                rows.append(dict(threshold=thr, postprocess=post, mean_dice=np.mean(ds), min_dice=np.min(ds),
                                 per_patient=json.dumps([round(x, 5) for x in ds])))
        ab = pd.DataFrame(rows); ab.to_csv(RESULTS / f"ablation_threshold_post_{MODE}.csv", index=False)
        print(ab.drop(columns="per_patient").to_string(index=False))
        base = ab[(ab.threshold == 0.5) & (~ab.postprocess)].iloc[0]
        best_thr_row = ab[~ab.postprocess].sort_values("mean_dice", ascending=False).iloc[0]
        THR = float(best_thr_row.threshold) if best_thr_row.mean_dice - base.mean_dice > 0.002 else 0.5
        a = ab[(ab.threshold == THR) & (~ab.postprocess)].iloc[0]; b = ab[(ab.threshold == THR) & (ab.postprocess)].iloc[0]
        da, db = np.array(json.loads(a.per_patient)), np.array(json.loads(b.per_patient))
        POST = bool(b.mean_dice > a.mean_dice and (db - da).min() > -0.005)
        print(f"selected threshold {THR}, post-processing {POST}")
        for eid, desc, res in (
                ("E-THR", "threshold sweep 0.3–0.7 (validation)", f"selected {THR}; mean Dice at 0.5 = {base.mean_dice:.4f}"),
                ("E-POST", "largest-2-components post-processing on/off (validation)",
                 f"off {a.mean_dice:.4f} / on {b.mean_dice:.4f} → {'adopted' if POST else 'not adopted'}")):
            register_experiment(eid, desc, "run", res, "indicative; same checkpoint, validation only")
        for eid, desc in (("E-WINDOW", "window [−1000, 300] vs [−1000, 400] (retraining)"),
                          ("E-AUG", "augmentation off vs on (retraining)"),
                          ("E-SPACING", "1.5 mm vs 2.0 mm in-plane spacing (retraining)"),
                          ("E-CV5", "5-fold cross-validation"), ("E-RTUTILS", "rt_utils rasterisation comparison"),
                          ("E-AUTOCAST", "float16 autocast controlled comparison"),
                          ("E-HOLEFILL", "hole-filling post-processing"), ("E-3DRENDER", "marching-cubes 3D renders")):
            register_experiment(eid, desc, "not run", "", "did not fit the one-day deadline / time budget")
        # calibration on validation voxels inside the body mask
        bins = np.linspace(0, 1, 11)
        conf, acc_, cnt = np.zeros(10), np.zeros(10), np.zeros(10)
        for p in val_ids:
            d = load_case(p, purpose="eval")
            body = body_mask(np.clip(d["image_hu"].astype(np.float32), *CONFIG["HU_CLIP"]))
            pr = VAL_PROBS[p][body][::20]; gt = refs[p][body][::20]
            idx = np.clip(np.digitize(pr, bins) - 1, 0, 9)
            for k in range(10):
                sel = idx == k
                conf[k] += pr[sel].sum(); acc_[k] += gt[sel].sum(); cnt[k] += sel.sum()
        conf_m = conf / np.maximum(cnt, 1); acc_m = acc_ / np.maximum(cnt, 1)
        ece = float((cnt / cnt.sum() * np.abs(acc_m - conf_m)).sum())
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.plot(conf_m[cnt > 0], acc_m[cnt > 0], "o-", label=f"model (ECE {ece:.4f})")
        ax.set_xlabel("mean predicted score in bin"); ax.set_ylabel("fraction of lung voxels")
        ax.set_title("Reliability diagram (validation, voxels in body)", fontsize=9); ax.legend(fontsize=7)
        savefig(fig, "results/calibration_reliability.png")
        print(f"ECE (10 bins, body voxels, 1/20 subsample) = {ece:.4f}; voxels per bin {cnt.astype(int).tolist()}")
        (RESULTS / f"postproc_selection_{MODE}.json").write_text(json.dumps(dict(threshold=THR, postprocess=POST, ece=ece)))
        log_decision("D-THRESHOLD", 6, "Inference threshold", "0.3–0.7", ab.drop(columns="per_patient").to_json(),
                     f"{THR}", "Validation only; 0.5 unless > 0.002 mean-Dice gain.")
        log_decision("D-POST", 6, "Post-processing", "none; largest 2 components ≥ 1 %",
                     f"off {a.mean_dice:.4f} / on {b.mean_dice:.4f}", f"{'largest-2-components' if POST else 'none'}",
                     "Validation only; must not hurt any patient by > 0.005.")

# %% [markdown]
# ## 21 Final selection & freezing (→ G7)
#
# **WHAT.** Write `work/frozen_recipe.json` (+ committed copy `results/frozen_recipe.json`): checkpoint SHA-256,
# preprocessing parameters, threshold, post-processing, orientation verdict, split, seed, git commit. **Then**, after
# the student's approval, evaluate the 24 internal-test patients exactly once.
#
# **WHY.** Freezing before looking at any test result is what makes the internal-test number an honest estimate.
# Nothing is revised after the internal test; disappointing numbers are reported as they are.
#
# **HOW.** The internal-test guard allows `eval` access only once the recipe exists; the access log and git history
# (recipe commit precedes evaluation) are checked by G7.

# %%
def current_recipe_dict() -> Dict[str, Any]:
    sel = json.loads((RESULTS / f"postproc_selection_{MODE}.json").read_text())
    SELECTED = json.loads((RESULTS / "selected_config.json").read_text())
    ck = CKPT_DIR / "best.pt"
    meta = torch.load(ck, map_location="cpu", weights_only=False)
    return dict(checkpoint=str(ck.relative_to(ROOT)), checkpoint_sha256=sha256_file(ck), checkpoint_epoch=int(meta["epoch"]),
                val_dice_mean_at_selection=float(meta["val_dice_mean"]), model=dict(arch="ResUNet3D", **SELECTED),
                preprocessing={k: CONFIG[k] for k in ("HU_CLIP", "WINDOW", "BODY_THRESHOLD_HU", "CROP_MARGIN_MM",
                                                      "TARGET_SPACING", "PAD_MULTIPLE")},
                canonical_codes="".join(CANONICAL), orientation_verdict="PROVISIONAL (anatomical landmarks; NIfTI "
                                                                         "header has no orientation codes)",
                threshold=sel["threshold"], postprocess=sel["postprocess"], sliding_window_overlap=0.5,
                split_file="results/split.json", seed=CONFIG["SEED"],
                git_commit=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                          text=True).stdout.strip(), frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"))


with Section("21a", "Freeze the recipe", phase=6, requires=["G6"], approvals=["APPROVAL-G6"]) as S:
    if S.active:
        if MODE == "full":
            if not FROZEN_RECIPE.exists():
                rec = current_recipe_dict()
                FROZEN_RECIPE.write_text(json.dumps(rec, indent=2))
                (RESULTS / "frozen_recipe.json").write_text(json.dumps(rec, indent=2))
                print("FROZEN:", json.dumps(rec, indent=2))
            else:
                print("recipe already frozen:", FROZEN_RECIPE.read_text())
        else:
            (WORK / "smoke_frozen_recipe.json").write_text(json.dumps(current_recipe_dict(), indent=2))
            print("smoke: recipe written to work/smoke_frozen_recipe.json (not a real freeze)")

# %%
with Section("21b", "Internal test (24 LCTSC-Test patients, once) and G7", phase=6, requires=["G6"],
             approvals=["APPROVAL-G6", "APPROVAL-G7"]) as S:
    if S.active and MODE == "full":
        rec = json.loads(FROZEN_RECIPE.read_text())
        assert sha256_file(ROOT / rec["checkpoint"]) == rec["checkpoint_sha256"], "checkpoint changed after freezing"
        out_f = RESULTS / "internal_test_per_patient.csv"
        split = json.loads(SPLIT_FILE.read_text())
        patch = tuple(rec["model"]["patch"])
        if not out_f.exists():
            model = load_model(ROOT / rec["checkpoint"])
            cases = [prep_case(p, patch, "eval") for p in split["internal_test"]]
            tdf, _ = eval_cases(model, cases, patch, rec["threshold"], rec["postprocess"], "eval")
            tdf.to_csv(out_f, index=False)
        tdf = pd.read_csv(out_f)
        summ = {m: summarise(tdf, m) for m in ("dice", "hd95_mm", "assd_mm", "sensitivity", "precision", "vs")}
        pd.DataFrame(summ).T.to_csv(RESULTS / "internal_test_summary.csv")
        print(pd.DataFrame(summ).T.round(4).to_string())
        print(tdf.groupby("site")[["dice", "hd95_mm"]].agg(["mean", "min"]).round(4).to_string())
        strip_plot(tdf, "Internal test Dice per patient (n = 24, frozen recipe)", "results/internal_test_dice_strip.png")
        g7 = Gate("G7")
        acc = pd.read_csv(INTERNAL_ACCESS_LOG)
        model_acc = acc[acc.purpose.isin(["train", "eval"])]
        g7.check("recipe exists before the internal-test evaluation", bool(model_acc.recipe_frozen.astype(str).eq("True").all()),
                 f"{len(model_acc)} model accesses, all after freezing={bool(model_acc.recipe_frozen.astype(str).eq('True').all())}",
                 "all model accesses with recipe_frozen=True")
        g7.check("exactly one internal-test evaluation run", model_acc.run_id.nunique() == 1,
                 model_acc.run_id.unique().tolist(), "1 run id")
        log = pd.read_csv(RESULTS / "decision_log.csv", dtype=str)
        sel_rows = log[log.decision_id.str.match(r"D-(THRESHOLD|POST|ARCH|SPACING|WINDOW|AUG)")]
        g7.check("selection decisions cite validation evidence only",
                 not sel_rows.evidence.str.contains("internal|hidden", case=False).any(), len(sel_rows), "no test evidence")
        g7.check("👤 frozen recipe approved", approved("APPROVAL-G7"), approved("APPROVAL-G7"), "APPROVAL-G7 row")
        g7.write()

# %% [markdown]
# ## 22 Hidden-test inspection
#
# **WHAT.** Re-inventory the hidden folders, verify the SHA-256 of every `CT.nii.gz` against the first inventory, and
# display each case in canonical orientation (no labels exist, so looking is allowed).
#
# **WHY.** Inputs must be unchanged; any folder lacking a CT must be listed, never silently skipped.
#
# **HOW.** `results/hidden_hashes.json` from §3; figure `figures/orientation/hidden_vs_train_canonical.png` from §7.

# %%
def hidden_folders() -> List[Path]:
    return [p for p in sorted(HIDDEN_DIR.iterdir()) if p.is_dir()]


def verify_hidden_hashes() -> Tuple[bool, Dict[str, str]]:
    rec = json.loads((RESULTS / "hidden_hashes.json").read_text())
    now = {p.name: sha256_file(p / CONFIG["HIDDEN_CT_NAME"]) for p in hidden_folders()
           if (p / CONFIG["HIDDEN_CT_NAME"]).exists()}
    return now == rec, now


with Section("22", "Hidden-test inspection", phase=7, requires=["G3"]) as S:
    if S.active:
        ok, now = verify_hidden_hashes()
        missing = [p.name for p in hidden_folders() if not (p / CONFIG["HIDDEN_CT_NAME"]).exists()]
        print(f"hashes unchanged: {ok}; cases with CT: {len(now)}; missing CT: {missing}")
        assert ok, "hidden CT hashes changed"

# %% [markdown]
# ## 23–24 Full-volume inference and restoration to the delivered grid
#
# **WHAT.** `predict_patient(folder) → uint8 mask` with `mask.shape == ct.shape`, using only the CT and the frozen
# recipe. Predictions are written first to `work/hidden_predictions/` and summarised in an approval package.
#
# **WHY.** The assignment's output contract: same shape, axis order, slice order and voxel correspondence as the
# delivered array; a binary uint8 array, no batch/channel axis; CT-only inference; frozen threshold/post-processing.
#
# **HOW.** The delivered array is used in its on-disk index order (never re-indexed); spacing from the header zooms
# (array-axis order by the NIfTI standard); `preprocess_ct` with the canonical codes (identity reorientation) →
# sliding window → `restore_to_grid` (soft score, linear) → threshold → post-processing → `uint8`.

# %%
def predict_patient(folder: Path, model: nn.Module, rec: Dict[str, Any]) -> np.ndarray:
    arr, sp = load_hidden_ct(folder)                       # read-only; never modified
    patch = tuple(rec["model"]["patch"])
    x, gm = preprocess_ct(arr, sp, CANONICAL, min_shape=patch)
    prob = restore_to_grid(sliding_window_predict(model, x, patch), gm)
    mask = (prob >= rec["threshold"]).astype(np.uint8)
    if rec["postprocess"]:
        mask = postprocess(mask)
    assert mask.shape == arr.shape and mask.dtype == np.uint8 and mask.ndim == 3
    return mask


with Section("23-24", "Hidden-test inference into work/ (approval package)", phase=7, requires=["G3"]) as S:
    if S.active:
        if MODE == "smoke":
            out_dir = WORK / "smoke_masks"
            if out_dir.exists():
                for f in out_dir.rglob("*.npy"):
                    f.unlink()
            rec = json.loads((WORK / "smoke_frozen_recipe.json").read_text())
            folders = [p for p in hidden_folders() if (p / CONFIG["HIDDEN_CT_NAME"]).exists()][:2]
            print("SMOKE: pipeline test — NOT predictions; must not inform any decision")
        else:
            assert FROZEN_RECIPE.exists(), "no hidden-test predictions before the recipe is frozen (G7)"
            out_dir = WORK / "hidden_predictions"
            rec = json.loads(FROZEN_RECIPE.read_text())
            folders = [p for p in hidden_folders() if (p / CONFIG["HIDDEN_CT_NAME"]).exists()]
        assert sha256_file(ROOT / rec["checkpoint"]) == rec["checkpoint_sha256"]
        model = load_model(ROOT / rec["checkpoint"])
        rows = []
        for p in folders:
            mask = predict_patient(p, model, rec)
            (out_dir / p.name).mkdir(parents=True, exist_ok=True)
            np.save(out_dir / p.name / CONFIG["MASK_NAME"], mask)
            arr, sp = load_hidden_ct(p)
            lab, ncomp = ndi.label(mask, structure=np.ones((3, 3, 3), bool))
            vol = float(mask.sum() * np.prod(sp) / 1e6)
            rows.append(dict(patient=p.name, shape=str(mask.shape), ct_shape=str(arr.shape), dtype=str(mask.dtype),
                             unique=str(np.unique(mask).tolist()), volume_L=vol, components_26=int(ncomp),
                             volume_warn=not (CONFIG["LUNG_VOLUME_L"][0] <= vol <= CONFIG["LUNG_VOLUME_L"][1])))
            print(rows[-1])
        pk = pd.DataFrame(rows)
        pk.to_csv(RESULTS / ("hidden_approval_package.csv" if MODE == "full" else "smoke_hidden_package.csv"), index=False)
        if MODE == "full":
            n = len(folders)
            fig, axs = plt.subplots(n, 3, figsize=(9, 3 * n))
            for r, p in enumerate(folders):
                arr, sp = load_hidden_ct(p)
                mask = np.load(out_dir / p.name / CONFIG["MASK_NAME"])
                three_plane(axs[r], arr.astype(np.float32), CANONICAL, sp, masks=[(mask, "red")], title=p.name)
            fig.suptitle("Hidden test: frozen-recipe predictions (red) on the delivered grid", fontsize=9)
            savefig(fig, "hidden/hidden_predictions_overlays.png")

# %% [markdown]
# ## 25 Mask export (only after explicit approval)
#
# **WHAT.** Copy each approved mask to `dataset/hidden_test_nifti/<patient>/lung_mask.npy`. **WHY.** The only permitted
# write into the hidden folders. **HOW.** Hashes verified before and after; folder names preserved.

# %%
with Section("25", "Mask export to hidden-test folders", phase=7, requires=["G7"],
             approvals=["APPROVAL-G7", "APPROVAL-HIDDEN-WRITE"]) as S:
    if S.active and MODE == "full":
        ok, _ = verify_hidden_hashes(); assert ok, "hashes changed before writing"
        for p in hidden_folders():
            src = WORK / "hidden_predictions" / p.name / CONFIG["MASK_NAME"]
            if src.exists():
                m = np.load(src)
                np.save(p / CONFIG["MASK_NAME"], m.astype(np.uint8))
        ok, _ = verify_hidden_hashes(); assert ok, "hashes changed after writing"
        print("masks written; CT hashes unchanged")

# %% [markdown]
# ## 26 Submission validation (→ G8)
#
# **WHAT.** Reload every saved mask and check the contract per folder → `results/submission_audit.csv`.
#
# **HOW.** Exactly one `lung_mask.npy`; shape == CT shape; dtype uint8; values ⊆ {0, 1}; finite; ndim 3; non-empty;
# CT hash unchanged; folder name unchanged; missing CTs listed explicitly.

# %%
with Section("26", "Submission validator (G8)", phase=7, requires=["G7"],
             approvals=["APPROVAL-G7", "APPROVAL-HIDDEN-WRITE"]) as S:
    if S.active and MODE == "full":
        rec_h = json.loads((RESULTS / "hidden_hashes.json").read_text())
        rows = []
        for p in hidden_folders():
            ctf = p / CONFIG["HIDDEN_CT_NAME"]
            r = dict(patient=p.name, has_ct=ctf.exists())
            masks = list(p.glob("*mask*.npy"))
            r["n_mask_files"] = len(masks)
            if ctf.exists() and len(masks) == 1:
                m = np.load(masks[0]); arr, _ = load_hidden_ct(p)
                r.update(shape_ok=m.shape == arr.shape, dtype_ok=m.dtype == np.uint8,
                         values_ok=set(np.unique(m).tolist()) <= {0, 1}, finite=bool(np.isfinite(m).all()),
                         ndim_ok=m.ndim == 3, non_empty=bool(m.any()), ct_hash_ok=sha256_file(ctf) == rec_h.get(p.name),
                         folder_ok=p.name in rec_h)
                r["status"] = "PASS" if all(v for k, v in r.items() if k.endswith(("_ok", "finite", "non_empty"))) else "FAIL"
            else:
                r["status"] = "MISSING_CT" if not ctf.exists() else "FAIL"
            rows.append(r)
        audit = pd.DataFrame(rows); audit.to_csv(RESULTS / "submission_audit.csv", index=False)
        print(audit.to_string(index=False))
        g8 = Gate("G8")
        with_ct = audit[audit.has_ct]
        g8.check("validator PASS for every patient with a CT", bool((with_ct.status == "PASS").all()),
                 f"{int((with_ct.status == 'PASS').sum())}/{len(with_ct)}", "all PASS")
        g8.check("CT hashes unchanged", verify_hidden_hashes()[0], "", "identical")
        g8.check("missing CTs reported", bool(audit.has_ct.all()), audit.loc[~audit.has_ct, "patient"].tolist(), "none",
                 critical=False)
        g8.check("👤 hidden-test write approved", approved("APPROVAL-HIDDEN-WRITE"), "", "approval row")
        g8.write()

# %% [markdown]
# ## 27 Results & limitations
#
# See `results/RESULTS.md` (generated after the final run) for the measured numbers. **Hidden test:** no labels exist,
# so only sanity statistics (volume, components, overlays) are reported — there is no hidden-test Dice.
#
# **Limitations.** 27 training patients; one 9-patient validation split (wide CI); domain shift to NSCLC-Radiomics
# (large tumours, atelectasis, possibly a different contour convention for tumour/bronchi — Q5); orientation of the
# hidden arrays established anatomically (PROVISIONAL), not from header codes; MPS non-determinism; scores not calibrated
# probabilities; no clinical validation; ablations requiring retraining were not run.
#
# ## 28 Conclusions & future work
#
# One concrete improvement: a 5-fold cross-validated ensemble (5 models, averaged soft scores) — uses all 36
# development patients for training while keeping selection honest, and reduces variance on out-of-distribution cases.

# %%
print("run status:", RESULTS / "run_status" / f"{RUN_ID}.csv")
print(pd.DataFrame(_RUN_ROWS).to_string(index=False))
