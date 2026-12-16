# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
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
# **Central notebook.** This notebook is the executable workflow, from raw DICOM to the submitted `lung_mask.npy`
# files. It contains configuration, calls, short glue code and displays. Every reusable implementation lives in the
# package `src/` (module map in `README.md`), with parameters in `config/config.py` and tests in `tests/`.
# Every major section opens with **WHAT / WHY / HOW**. Every claim points to a gate CSV (`results/gates/`), a
# decision-log row (`results/decision_log.csv`), a table (`results/tables/`) or a figure (`figures/`).
#
# **Source attribution.** "Lab L08" etc. refer to the course lab lectures (`docs/course/`). External literature is
# cited by author (Çiçek et al. 2016; Taha & Hanbury 2015; Guo et al. 2017). The assignment is `docs/assignment.txt`.
#
# **Clinical disclaimer.** A high Dice on this dataset is *not* clinical validation.
#
# **Cell roles.** Each code cell's first line carries a tag: `[SETUP]`, `[EXPLORATORY]`, `[DATA PREPARATION]`,
# `[QC GATE]`, `[TRAINING]`, `[VALIDATION]`, `[INTERNAL TEST]`, `[HIDDEN-TEST INFERENCE]`, `[SUBMISSION]` or
# `[PRESENTATION]`.

# %% [markdown]
# ## 1 Overview `[SETUP]`
#
# **WHAT.** Train a residual 3D U-Net from random initialisation to segment the union `Lung_L ∪ Lung_R` on LCTSC
# (60 patients, 3 sites). Then produce binary masks on the *exact delivered grid* of the 10 hidden-test CTs
# (`LUNG1-001…010`, NSCLC-Radiomics IDs, i.e. a domain shift).
#
# **WHY.** The assignment scores the mean per-patient 3D Dice on the delivered grid. Any geometric error (flip,
# permutation, off-by-one crop restore) destroys that score even with a perfect network, so geometry is verified
# *before* learning.
#
# **HOW.** The work runs in phases separated by quality gates G0–G8. Each gate is written by `utils.Gate` to
# `results/gates/gate_<Gx>_<scope>.csv`, and a critical FAIL raises. A gate counts as passed only in `full` scope,
# from a fresh-kernel papermill run, with its pytest files passing. `MODE="smoke"` runs the same module functions and
# checks on 5 training patients (scope `smoke`). A section whose prerequisite gate or 👤 approval is missing is
# *skipped* and reported in `results/run_status/<run_id>.csv`, never bypassed.
#
# | Phase | Sections | Gate | Main modules |
# |---|---|---|---|
# | 1 Discovery | 1–3 | G0 | data_analysis, dicom_reader, rtstruct_reader |
# | 2 Reconstruction | 4–5 | G1, G2 | dicom_reader, rtstruct_reader, geometry |
# | 3 Geometry QC | 6–7 | G2 👤, G3 👤 | data_analysis, visualization |
# | 4 Preprocessing, split | 8–11 | G4, G5 👤 | preprocessing, dataset, augmentation |
# | 5 Model | 12–14 | G6 👤 | model, losses, metrics, training |
# | 6 Training & selection | 15–21 | G7 👤 | training, evaluation, inference |
# | 7 Inference & submission | 22–28 | G8 👤 | inference, preprocessing |

# %%
# [SETUP] MPS process guard — must run before anything imports torch (CLAUDE.md §2.1)
import os
import sys

assert "torch" not in sys.modules, "torch already imported: restart the kernel so that the MPS guard takes effect"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"          # assignment, never setdefault

# %% tags=["parameters"]
# [SETUP] papermill parameters (only these are overridden per run)
MODE = "smoke"          # "smoke" | "full"
PHASE_LIMIT = 7         # highest phase executed
RUN_ID = ""             # default: timestamp_mode_pN

# %% [markdown]
# ## 2 Imports, configuration, environment, MPS smoke test `[SETUP]`
#
# **WHAT.** Locate the project root, import the package, build the effective configuration, record the environment
# and test every operator the model, loss and optimiser need on Apple MPS.
#
# **WHY.** `PYTORCH_ENABLE_MPS_FALLBACK=0` must be in effect *before* torch is imported. Otherwise an unsupported
# operator would silently run on the CPU, which changes speed (and occasionally numerics) without leaving a trace.
# Recording module hashes at import time lets a later gate cell detect a module edited after import (a stale kernel).
#
# **HOW.**
# - The root is found by walking upward until `CLAUDE.md` and `src/` exist, so the notebook works from the root, from
#   `notebooks/` and under papermill.
# - `config.load_config()` merges the papermill parameters and is saved to `work/logs/<run_id>_config.json`.
# - `utils.environment_report()` writes `results/environment.json`.
# - `utils.mps_operator_smoke_test()` compares forward outputs and input gradients on MPS vs CPU and writes
#   `results/tables/device_smoke_test.csv`.

# %%
# [SETUP] project root, imports, configuration
import json
import time
from pathlib import Path

_p = Path.cwd().resolve()
ROOT = next(q for q in [_p, *_p.parents] if (q / "CLAUDE.md").exists() and (q / "src").is_dir())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import src  # noqa: E402  (MPS guard of the package)
assert Path(src.__file__).resolve().is_relative_to(ROOT), "src imported from outside the project root"

import inspect  # noqa: E402

import matplotlib  # noqa: E402
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from config.config import load_config, to_json  # noqa: E402
from src import (augmentation, data_analysis, dataset, dicom_reader, evaluation, geometry, inference,  # noqa: E402
                 metrics, model, preprocessing, rtstruct_reader, training, utils, visualization)

RUN_ID = RUN_ID or time.strftime("%Y%m%d-%H%M%S") + f"_{MODE}_p{PHASE_LIMIT}"
cfg = load_config(ROOT, {"mode": MODE, "phase_limit": PHASE_LIMIT, "run_id": RUN_ID})
utils.ensure_dirs(cfg)
(cfg.path("logs") / f"{RUN_ID}_config.json").write_text(to_json(cfg))
utils.set_seed(cfg.seed)
RS = utils.RunStatus(cfg)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
pd.set_option("display.width", 200, "display.max_columns", 40)
print(f"ROOT {ROOT}\nRUN_ID {RUN_ID}  MODE {MODE}  PHASE_LIMIT {PHASE_LIMIT}  DEVICE {DEVICE}")


def savefig(fig, name):
    return visualization.savefig(cfg, fig, name)


# %%
# [SETUP] environment record and MPS operator smoke test
with RS.section("2", "Environment record and MPS operator smoke test", 1, "SETUP") as S:
    if S.active:
        env = utils.environment_report(cfg)
        print(json.dumps({k: v for k, v in env.items() if k not in ("module_hashes", "packages")}, indent=1))
        assert env["mps_available"], "MPS not available: this project targets Apple MPS (no silent CPU fallback)"
        ops = utils.mps_operator_smoke_test(cfg)
        print(ops.to_string(index=False))

# %% [markdown]
# **Interpretation.** Every operator returns `OK`: forward and gradient differences between MPS and CPU are at
# float32 round-off level, so no operator has to be replaced. MPS kernels are still not bit-deterministic, so seeding
# makes sampling and initialisation reproducible but not the exact training trajectory.

# %% [markdown]
# ## 3 Dataset discovery & metadata (→ G0) `[EXPLORATORY]` `[QC GATE]`
#
# **WHAT.** Audit the TCIA manifest, index every DICOM file by header (not by folder name), check every RTSTRUCT's
# references, and inventory the hidden test with SHA-256 hashes.
#
# **WHY.** Lab L08's pipeline starts with *metadata → pair → reconstruct*. A mis-paired RTSTRUCT, a duplicated series or
# a contour that is not on a CT slice plane cannot be fixed later. Metadata missingness is reported with its
# denominators (Lab L01). The hidden inputs must never change, so their hashes are recorded at the first inventory
# (`results/tables/hidden_hashes.json`, never overwritten) and re-verified before and after any write.
#
# **HOW.**
# - `data_analysis.metadata_audit`, `dicom_reader.load_dicom_index` (header index cached in `work/dicom_index.csv`).
# - `data_analysis.rtstruct_audit` → `rtstruct_reader.inspect_rtstruct`.
# - `data_analysis.hidden_inventory`.
# - Verified by gate G0 together with `tests/test_geometry.py` and `tests/test_rtstruct.py`.

# %%
# [QC GATE] G0
with RS.section("3", "Dataset discovery, metadata and hidden inventory (G0)", 1, "QC GATE") as S:
    if S.active:
        meta = pd.read_csv(cfg.path("meta_csv"))
        PATIENTS_ALL = sorted(meta["PatientID"].unique())
        patients = PATIENTS_ALL if MODE == "full" else list(cfg.smoke_patients)
        ma = data_analysis.metadata_audit(meta)
        ma["missingness"].to_csv(cfg.path("tables") / "metadata_missingness.csv", index=False)
        print("metadata missingness (rows):\n", ma["missingness"].to_string(index=False))
        print("completion:", ma["completion"], "| RTSTRUCT manufacturers:", ma["rt_manufacturers"])
        g0 = utils.gate(cfg, "G0")
        if MODE == "full":
            g0.check("metadata: 60 patients, 1 CT + 1 RTSTRUCT in 1 study each", ma["n_patients"] == 60 and ma["structure_ok"],
                     f"{ma['n_patients']} patients; structure ok={ma['structure_ok']}", "60 and all True")
        else:
            g0.skip("metadata: 60 patients, 1 CT + 1 RTSTRUCT in 1 study each", "60 and all True", "SKIPPED (smoke)")
        g0.check("no duplicated series", ma["n_dup_series"] == 0, ma["n_dup_series"], "0")
        dindex = dicom_reader.load_dicom_index(cfg)
        want = meta[meta["PatientID"].isin(patients)]
        n_present = int(want["SeriesInstanceUID"].isin(set(dindex["SeriesInstanceUID"])).sum())
        g0.check("DICOM present for every series", n_present == len(want), f"{n_present}/{len(want)}", "all present")
        rt_audit = data_analysis.rtstruct_audit(cfg, dindex, patients)
        rt_audit.to_csv(cfg.path("tables") / f"rtstruct_audit_{MODE}.csv", index=False)
        print(rt_audit.drop(columns=["roi_names"]).to_string(index=False))
        ref_ok = rt_audit.ref_series_ok & rt_audit.for_ok
        g0.check("RTSTRUCT references its CT series and frame of reference", bool(ref_ok.all()),
                 f"{int(ref_ok.sum())}/{len(rt_audit)}", "all")
        g0.check("RTSTRUCT referenced SOP instances all present in CT", bool(rt_audit.ref_sops_all_present.all()),
                 f"{int(rt_audit.ref_sops_all_present.sum())}/{len(rt_audit)}", "all", critical=False)
        mx = float(rt_audit.lung_contour_plane_max_dist_mm.max())
        g0.check("lung contours lie on CT slice planes", mx <= cfg.tol_contour_plane_mm, f"{mx:.4f} mm",
                 f"≤ {cfg.tol_contour_plane_mm} mm (provisional)")
        g0.check("usable patients (no exclusions)", len(rt_audit) == len(patients), f"{len(rt_audit)}/{len(patients)}",
                 "all usable; any exclusion needs approval", critical=False)
        inv = data_analysis.hidden_inventory(cfg)
        inv.to_csv(cfg.path("tables") / "hidden_inventory.csv", index=False)
        hashes = {r.patient: r.sha256_file for r in inv.itertuples() if r.has_ct}
        if not inference.hashes_path(cfg).exists():                       # first inventory only — never overwritten
            inference.hashes_path(cfg).write_text(json.dumps(hashes, indent=2))
        recorded = json.loads(inference.hashes_path(cfg).read_text())
        print(inv.drop(columns=["sha256_file", "sha256_array"]).to_string(index=False))
        missing_ct = inv.loc[~inv.has_ct, "patient"].tolist()
        g0.check("hidden inventory complete (every folder has a CT)", not missing_ct,
                 f"{int(inv.has_ct.sum())}/{len(inv)} with CT; missing={missing_ct}", "10/10", critical=False)
        g0.check("no hidden ID overlaps LCTSC", not (set(inv.patient) & set(PATIENTS_ALL)),
                 len(set(inv.patient) & set(PATIENTS_ALL)), "0")
        g0.check("SHA-256 recorded and unchanged for every hidden CT", recorded == hashes, f"{len(hashes)} hashes",
                 "identical to first inventory")
        g0.check("hidden NIfTI carries orientation codes (qform/sform)",
                 bool(((inv.qform_code > 0) | (inv.sform_code > 0)).all()),
                 f"qform={inv.qform_code.unique().tolist()} sform={inv.sform_code.unique().tolist()}", "> 0",
                 critical=False, detail="codes 0 → nibabel's fallback affine; orientation must come from anatomy (G3)")
        g0.tests(utils.run_pytest(cfg, ["test_geometry.py", "test_rtstruct.py"]))
        RS.assert_modules_unchanged()
        print(g0.write().to_string(index=False))

# %% [markdown]
# **Interpretation (G0).** The manifest is internally consistent. The RTSTRUCT of `LCTSC-Test-S1-101` comes from
# Plastimatch rather than MIM, but it references the same CT series. The hidden NIfTI headers contain voxel sizes but
# *no orientation codes* (`qform_code = sform_code = 0`), so the anatomical direction of the array axes must be
# established from image content in §6 (G3). 👤 **G0 approval** (`APPROVAL-G0`): no patient is excluded.

# %% [markdown]
# ## 4 CT DICOM reconstruction (→ G1) `[DATA PREPARATION]`
#
# **WHAT.** Rebuild each CT as a float32 HU volume with an explicit 4×4 *index → LPS* affine.
#
# **WHY.** Lab L01: slices are ordered by their projection on the slice normal, $t_k = \mathbf n\cdot\mathbf p_k$ with
# $\mathbf n = \mathbf u\times\mathbf v$, where $\mathbf u,\mathbf v$ are the row and column direction cosines from
# `ImageOrientationPatient` and $\mathbf p_k$ is `ImagePositionPatient`. File names and `InstanceNumber` are not
# geometry. HU = slope·SV + intercept is applied once per slice in float32 (the course helper casts to int16 *before*
# rescaling; that is avoided here).
#
# **HOW.** Array layout `vol[i, j, k]` with *i = column index, j = row index, k = sorted slice*, and
# $$\mathbf x_{\text{LPS}} = \mathbf p_0 + i\,\Delta_c\,\mathbf u + j\,\Delta_r\,\mathbf v + k\,\delta\,\mathbf n,$$
# where `PixelSpacing = [Δr, Δc]` (row spacing first!). Implementation: `dicom_reader.load_ct_series`,
# `geometry.affine_from_dicom`. Checks (G1):
# - regular stack;
# - single orientation and frame of reference;
# - HU applied once (vs `pydicom` modality LUT);
# - affine round trip on 1000 random voxels;
# - the affine reproduces every slice's `ImagePositionPatient`.
#
# Unit-tested on a synthetic shuffled series (`tests/test_geometry.py`).

# %%
# [DATA PREPARATION] the sorting and affine code under test (displayed, not re-typed)
print(inspect.getsource(geometry.affine_from_dicom))

# %% [markdown]
# ## 5 RTSTRUCT interpretation & rasterisation (→ G2) `[DATA PREPARATION]`
#
# **WHAT.** Convert the `Lung_L` and `Lung_R` contour polygons (mm, LPS) into voxel masks on the CT grid.
#
# **WHY.** Contour vertices are physical coordinates, *not* indices: they must go through the inverse affine. The
# polygon-fill convention (which boundary voxels count as inside) creates a ±0.5-voxel partial-volume ambiguity that no
# method can remove; it is part of the reference itself.
#
# **HOW.** Rule (decision D-RASTER), implemented in `rtstruct_reader.rasterise_contours`:
# - vertices → $A^{-1}$ → fractional (i, j, k);
# - `skimage.draw.polygon` fills the voxels whose *centres* lie inside the polygon;
# - several contours of one ROI on one slice are combined with the **even–odd (XOR)** rule, which represents nested
#   contours as holes; overlapping non-nested contours are reported;
# - only `CLOSED_PLANAR` contours are rasterised;
# - ROI matching (`match_lung_rois`): the normalised name must equal `lungl` / `lungr`, exactly once each.
#
# Verification (G2):
# - contour-vertex → mask-boundary distance;
# - left/right via the affine;
# - lung HU, volume (|det A| × count) and connected components;
# - comparison with `rt_utils` on 5 patients. Agreement there does *not* prove correctness; the physical checks do.
#
# **Cache.** Cases reconstructed in an earlier run with the identical (verbatim-migrated) code are reused from
# `dataset/processed/cases/`. Their equivalence to the current modules is *proven* by rebuilding 3 patients from DICOM
# and comparing arrays exactly (`data_analysis.verify_cached_case`).

# %%
# [QC GATE] G1 and G2
with RS.section("4-5", "CT reconstruction and RTSTRUCT rasterisation (G1, G2)", 2, "QC GATE", requires=["G0"]) as S:
    if S.active:
        meta = pd.read_csv(cfg.path("meta_csv"))
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else list(cfg.smoke_patients)
        dindex = dicom_reader.load_dicom_index(cfg)
        recon_csv = cfg.path("tables") / f"reconstruction_qc_{MODE}.csv"
        full_csv = cfg.path("tables") / "reconstruction_qc_full.csv"         # smoke may reuse full-mode rows
        src_csv = recon_csv if recon_csv.exists() else full_csv
        old = pd.read_csv(src_csv) if src_csv.exists() else pd.DataFrame(columns=["PatientID"])
        rows = [dict(r) for _, r in old.iterrows()
                if r["PatientID"] in patients and dicom_reader.case_path(cfg, r["PatientID"]).exists()]
        done = {r["PatientID"] for r in rows}
        for pid in patients:
            if pid not in done:
                t0 = time.time(); rows.append(data_analysis.reconstruct_case(cfg, pid, dindex))
                print(f"{pid}: reconstructed in {time.time() - t0:.1f} s", flush=True)
                pd.DataFrame(rows).to_csv(recon_csv, index=False)
        rq = pd.DataFrame(rows).sort_values("PatientID").reset_index(drop=True)
        rq.to_csv(recon_csv, index=False)
        ver = pd.DataFrame([data_analysis.verify_cached_case(cfg, p, dindex)
                            for p in [patients[0], patients[len(patients) // 2], patients[-1]]])
        print("cache reproduced by current modules:\n", ver.to_string(index=False))
        cache_ok = bool((ver.hu_max_abs_diff == 0).all() and ver.lung_left_equal.all() and ver.lung_right_equal.all()
                        and (ver.affine_max_abs_diff < 1e-9).all())

        g1 = utils.gate(cfg, "G1")
        g1.check("cached cases reproduced exactly by the current modules (3 patients)", cache_ok,
                 ver[["PatientID", "hu_max_abs_diff", "lung_left_equal", "lung_right_equal"]].to_dict("records"),
                 "identical arrays")
        g1.check("regular slice stack", bool((rq.ct_slice_irregularity_mm <= cfg.tol_slice_regularity_mm).all()),
                 f"max {rq.ct_slice_irregularity_mm.max():.4f} mm", f"≤ {cfg.tol_slice_regularity_mm} mm (provisional)")
        one = (rq.ct_n_orientations == 1) & (rq.ct_n_for == 1) & (rq.ct_n_series == 1)
        g1.check("one orientation, frame of reference and series per CT", bool(one.all()),
                 f"{int(one.sum())}/{len(rq)}", "all 1")
        g1.check("HU applied exactly once", bool((rq.ct_hu_once_max_diff <= cfg.tol_hu_once).all()),
                 f"max |Δ| {rq.ct_hu_once_max_diff.max():.3g} HU", f"≤ {cfg.tol_hu_once} HU")
        g1.check("affine round trip (1000 random voxels)",
                 bool((rq.ct_affine_roundtrip_err_vox < cfg.tol_affine_roundtrip_vox).all()),
                 f"max {rq.ct_affine_roundtrip_err_vox.max():.2e} vox", f"< {cfg.tol_affine_roundtrip_vox} voxel")
        g1.check("affine reproduces every ImagePositionPatient", bool((rq.ct_affine_vs_ipp_err_mm < 1e-3).all()),
                 f"max {rq.ct_affine_vs_ipp_err_mm.max():.2e} mm", "< 1e-3 mm")
        air_ok = rq.air_median_hu.between(*cfg.air_hu)
        g1.check("air outside the body ≈ −1000 HU", bool(air_ok.all()),
                 f"range [{rq.air_median_hu.min():.0f}, {rq.air_median_hu.max():.0f}] HU", "−1000 ± 50 HU",
                 critical=False, detail="outside-FOV padding (< −1024 HU) is clipped to −1024 in preprocess_ct; max "
                                        f"fraction < −1024: {rq.frac_below_m1024.max():.3f}; outliers: "
                                        + ",".join(rq.PatientID[~air_ok]))
        g1.tests(utils.run_pytest(cfg, ["test_geometry.py"]))
        RS.assert_modules_unchanged()
        print(g1.write().to_string(index=False))

        # rt_utils comparison (≥ 1 per site + S1-101; data-preparation QC access, logged by the guard)
        rtu = []
        for pid in (cfg.rtutils_patients if MODE == "full" else cfg.smoke_patients[:2]):
            dataset.guard_internal_test(cfg, pid, "qc")
            di = dindex[dindex.PatientID == pid]
            ct_dir = (ROOT / di[di.Modality == "CT"].iloc[0]["path"]).parent
            rt_file = ROOT / di[di.Modality == "RTSTRUCT"].iloc[0]["path"]
            try:
                own = dicom_reader.read_case_file(cfg, pid)["lung"]
                rtu.append(dict(PatientID=pid, **rtstruct_reader.compare_with_rtutils(ct_dir, rt_file, own), error=""))
            except Exception as e:                       # reported, never hidden
                rtu.append(dict(PatientID=pid, dice_same_order=np.nan, dice_reversed=np.nan, slice_order="",
                                error=f"{type(e).__name__}: {str(e)[:150]}"))
        rtu = pd.DataFrame(rtu); rtu.to_csv(cfg.path("tables") / f"rtutils_comparison_{MODE}.csv", index=False)
        print(rtu.to_string(index=False))

        g2 = utils.gate(cfg, "G2")
        g2.check("exactly one Lung_L and one Lung_R, both non-empty",
                 bool(((rq.Lung_L_voxels > 0) & (rq.Lung_R_voxels > 0)).all()),
                 f"min voxels L={rq.Lung_L_voxels.min()} R={rq.Lung_R_voxels.min()}", "> 0 (matcher raises otherwise)")
        med = rq[["Lung_L_vertex_boundary_median_vox", "Lung_R_vertex_boundary_median_vox"]].max(1)
        p95 = rq[["Lung_L_vertex_boundary_p95_vox", "Lung_R_vertex_boundary_p95_vox"]].max(1)
        g2.check("vertex→boundary median not > 1 voxel", bool((med <= 1.0).all()), f"max {med.max():.3f} vox", "≤ 1 voxel")
        g2.check("vertex→boundary median ≤ 0.5 voxel (target)", bool((med <= 0.5).all()), f"max {med.max():.3f} vox",
                 "≤ 0.5 (target)", critical=False)
        g2.check("vertex→boundary p95 ≤ 1.0 voxel (target)", bool((p95 <= 1.0).all()), f"max {p95.max():.3f} vox",
                 "≤ 1.0 (target)", critical=False)
        lr = rq.lungL_x_mm > rq.lungR_x_mm
        g2.check("left/right via affine: Lung_L centroid has larger LPS-x", bool(lr.all()), f"{int(lr.sum())}/{len(rq)}", "all")
        hu_ok = rq.lung_mean_hu.between(*cfg.lung_mean_hu)
        g2.check("mean lung HU plausible", bool(hu_ok.all()),
                 f"range [{rq.lung_mean_hu.min():.0f}, {rq.lung_mean_hu.max():.0f}]; max frac>−300 HU "
                 f"{rq.lung_frac_above_m300.max():.3f}", f"{cfg.lung_mean_hu} (provisional)", critical=False,
                 detail="outliers: " + ",".join(rq.PatientID[~hu_ok]) + " — investigated in D-HU-OUTLIERS")
        v_ok = rq.lung_volume_L.between(*cfg.lung_volume_l)
        g2.check("lung volume plausible (never an exclusion rule)", bool(v_ok.all()),
                 f"range [{rq.lung_volume_L.min():.2f}, {rq.lung_volume_L.max():.2f}] L", f"{cfg.lung_volume_l} L",
                 critical=False, detail="outliers: " + ",".join(rq.PatientID[~v_ok]))
        fov = rq[["Lung_L_frac_vertices_outside_fov", "Lung_R_frac_vertices_outside_fov"]].max(1)
        g2.check("contour vertices inside the CT FOV", bool((fov == 0).all()), f"max fraction {fov.max():.4f}", "0",
                 critical=False)
        ov = rq[["Lung_L_n_overlapping_nonnested", "Lung_R_n_overlapping_nonnested"]].sum(1)
        g2.check("no overlapping non-nested contours", bool((ov == 0).all()), f"total {int(ov.sum())}", "0",
                 critical=False, detail="patients: " + ",".join(rq.PatientID[ov > 0]))
        types = set().union(*[set(json.loads(s)) for c in ("Lung_L_contour_types", "Lung_R_contour_types") for s in rq[c]])
        g2.check("only CLOSED_PLANAR lung contours", types <= {"CLOSED_PLANAR"}, ",".join(sorted(types)),
                 "CLOSED_PLANAR only", critical=False)
        g2.check("26-connected components of the lung union reported", True,
                 f"range {rq.lung_components_26.min()}–{rq.lung_components_26.max()}", "reported", critical=False)
        rtu_ok = rtu.dropna(subset=["dice_same_order"])
        if len(rtu_ok):
            g2.check("rt_utils comparison (agreement ≠ correctness)", bool((rtu_ok[["dice_same_order", "dice_reversed"]]
                                                                           .max(1) > 0.95).all()),
                     rtu[["PatientID", "dice_same_order", "dice_reversed", "slice_order"]].round(4).to_dict("records"),
                     "Dice > 0.95 in the better slice order", critical=False,
                     detail=f"{len(rtu_ok)}/{len(rtu)} patients compared; errors: {rtu.error[rtu.error != ''].tolist()}")
        else:
            g2.check("rt_utils comparison", None, "", "≥ 5 patients", critical=False, status="NOT_RUN",
                     detail=f"rt_utils failed on every patient: {rtu.error.tolist()}")
        g2.check("👤 QC gallery reviewed by the student", utils.approved(cfg, "APPROVAL-G2"), "", "APPROVAL-G2 row",
                 critical=False, detail="gallery figures/qc/qc_gallery_*.png (§7)")
        g2.tests(utils.run_pytest(cfg, ["test_rtstruct.py"]))
        RS.assert_modules_unchanged()
        print(g2.write().to_string(index=False))
        if MODE == "full":
            out = rq.loc[~hu_ok, ["PatientID", "lung_mean_hu", "lung_volume_L", "lung_frac_above_m300"]]
            utils.log_decision(cfg, "D-HU-OUTLIERS", 2, "Mean lung HU above −650 HU in some patients: error or anatomy?",
                               "exclude; re-rasterise; accept as physiological",
                               out.round(3).to_json(orient="records"),
                               "accept; no exclusion (volume/HU are never exclusion rules)",
                               "All outliers have small lung volumes and correct L/R and contour fit (vertex→boundary "
                               "≤ 1 voxel); denser parenchyma (expiration, dependent atelectasis, small lungs) raises the "
                               "mean HU. QC gallery reviewed (APPROVAL-G2).", status="frozen")

# %% [markdown]
# **Interpretation (G1/G2).** Every CT is a regular axial stack, HU are applied once and the affine round trip is exact
# to floating-point precision. The vertex→boundary distance measures how faithfully the polygon fill follows the
# contour. A median well below 0.5 voxel means the residual is dominated by the fill convention, not by a geometric
# error. Volume and HU outliers are reviewed in the QC gallery (D-HU-OUTLIERS) and are never used to exclude a patient.

# %% [markdown]
# ## 6 Image–mask geometry verification and hidden-test orientation (→ G3) `[QC GATE]`
#
# **WHAT.** (a) Define one canonical array convention. (b) Establish the anatomical direction of the hidden-test array
# axes, which the NIfTI header does not encode (`qform_code = sform_code = 0`).
#
# **WHY.** The assignment requires the mask on the *delivered* grid. The network learns anatomy in a fixed layout: if the
# hidden arrays were, say, cranio-caudally reversed relative to training, its predictions would be garbage. Equal shapes
# prove nothing (demonstrated in §7 with a flipped mask).
#
# **HOW.** Anatomical rules (`data_analysis.landmark_orientation`) are each **validated on the 60 LCTSC CTs**, whose
# orientation is known exactly from DICOM, and then applied to every hidden CT:
# 1. *LR vs AP axis:* the chest is wider than it is deep.
# 2. *Posterior:* bone (> 250 HU) is concentrated posteriorly (spine, scapulae, posterior ribs).
# 3. *Left side (primary):* the heart (soft tissue −200…200 HU between the lungs at 20–80 % of the lung height) lies on
#    the patient's left. *Auxiliary, reported only:* the right lung is larger. A first attempt used that auxiliary rule
#    as the primary one; it was right in only 45/60 CTs, the gate failed, and the rule was replaced (D-G3-ATTEMPT1).
# 4. *Superior:* the lung-volume centroid lies in the inferior half of the lungs' cranio-caudal extent (broad base).
#
# The hidden release is assumed to share one orientation (one conversion pipeline). The per-axis majority is accepted
# only if the binomial probability that it is wrong, given the LCTSC-measured error rate, is < 10⁻³
# (`data_analysis.hidden_consensus`). The verdict is at best `PROVISIONAL`: anatomy cannot detect sub-voxel shifts. Our
# masks are produced *in the delivered index order*, however, so the only risk is a mis-identified axis direction.
# Landmark tables computed earlier by the identical code are reused, and recomputing 2 LCTSC and 1 hidden case must
# reproduce them.

# %%
# [QC GATE] G3
with RS.section("6", "Geometry verification and hidden-test orientation (G3)", 3, "QC GATE",
                requires=["G0", "G1", "G2"]) as S:
    if S.active:
        meta = pd.read_csv(cfg.path("meta_csv"))
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else list(cfg.smoke_patients)
        ds_ = cfg.landmark_downsample

        def _lm_lctsc(pid):
            d = dataset.load_case(cfg, pid, purpose="qc")
            r = data_analysis.landmark_orientation(d["image_hu"], d["spacing"], ds_)
            r.update(PatientID=pid, true_codes="".join(str(c) for c in d["axis_codes"]))
            return r

        def _lm_hidden(p):
            arr, sp = preprocessing.load_hidden_ct(cfg, p)
            r = data_analysis.landmark_orientation(arr, sp, ds_)
            r.update(patient=p.name, shape=str(arr.shape), zooms=str(tuple(sp)))
            return r
        lm_csv = cfg.path("tables") / f"landmark_validation_lctsc_{MODE}.csv"
        lm = pd.read_csv(lm_csv) if lm_csv.exists() else pd.DataFrame([_lm_lctsc(p) for p in patients])
        lm.to_csv(lm_csv, index=False)
        hid_csv = cfg.path("tables") / "landmark_hidden.csv"
        hfolders = [p for p in inference.hidden_folders(cfg) if (p / cfg.hidden_ct_name).exists()]
        hid = pd.read_csv(hid_csv) if hid_csv.exists() else pd.DataFrame([_lm_hidden(p) for p in hfolders])
        hid.to_csv(hid_csv, index=False)
        # reproducibility of the cached landmark tables with the current modules
        rep = [(_lm_lctsc(p), lm.set_index("PatientID").loc[p]) for p in (patients[0], patients[-1])]
        rep.append((_lm_hidden(hfolders[0]), hid.set_index("patient").loc[hfolders[0].name]))
        rep_ok = all(a["codes"] == b["codes"] and np.isclose(a["heart_offset_mm"], b["heart_offset_mm"])
                     and np.isclose(a["si_centroid_rel"], b["si_centroid_rel"]) for a, b in rep)
        acc = data_analysis.landmark_rule_accuracy(lm)
        print("rule accuracy on LCTSC (known DICOM orientation):", acc)
        print(hid[["patient", "codes", "ap_bone_offset_mm", "heart_offset_mm", "lr_lungsize_code",
                   "si_centroid_rel"]].round(3).to_string(index=False))
        hidden_codes, p_wrong = data_analysis.hidden_consensus(hid, acc)
        print("consensus", hidden_codes, json.dumps(p_wrong, indent=1))
        g3 = utils.gate(cfg, "G3")
        g3.check("cached landmark tables reproduced by the current modules (3 cases)", rep_ok, rep_ok, "identical")
        g3.check("primary NIfTI↔ct.npy comparison", None, "", "array_equal after stated permutation", critical=False,
                 status="NOT_RUN", detail="this release provides only CT.nii.gz (no ct.npy); masks are produced on "
                                          "the NIfTI array grid as loaded by nibabel (identity index order)")
        g3.check("NIfTI orientation codes available", False, "qform_code=sform_code=0", "> 0", critical=False,
                 detail="aff2axcodes would return nibabel's fallback 'LAS' — not evidence")
        for k in ("LR/AP axis (body width)", data_analysis.RULES[1], data_analysis.RULES[0], data_analysis.RULES[2]):
            a, b = acc[k]
            if MODE == "full":
                g3.check(f"rule accuracy on LCTSC: {k}", a / b >= cfg.landmark_min_accuracy, f"{a}/{b}",
                         f"≥ {cfg.landmark_min_accuracy:.0%} (provisional)")
            else:
                g3.check(f"rule accuracy on smoke subset: {k}", True, f"{a}/{b}", "reported (smoke)", critical=False)
        a, b = acc["LR sign (right lung larger) [auxiliary]"]
        g3.check("auxiliary rule (right lung larger) reported", True, f"{a}/{b}", "reported only", critical=False)
        worst = max(v["p_majority_wrong"] for v in p_wrong.values())
        g3.check("hidden: probability that the per-axis majority is wrong", worst < cfg.landmark_max_p_wrong,
                 f"max {worst:.2e}", f"< {cfg.landmark_max_p_wrong} (binomial, LCTSC error rate)", detail=json.dumps(p_wrong),
                 critical=MODE == "full")
        g3.check("hidden cases unanimous on every axis", bool((hid["codes"] == "".join(hidden_codes)).all()),
                 hid["codes"].value_counts().to_dict(), "unanimous", critical=False,
                 detail="dissenting cases are attributed to the rule's LCTSC-measured error rate")
        g3.check("canonical codes in config equal the hidden consensus", tuple(cfg.canonical_codes) == hidden_codes,
                 "".join(hidden_codes), "".join(cfg.canonical_codes))
        sp_ok = all(abs(eval(z)[2] - 3.0) < 0.01 for z in hid["zooms"]) and all(88 <= eval(s)[2] <= 134 for s in hid["shape"])
        g3.check("slice axis consistency (axis 2: 3.0 mm, 88–134 slices)", sp_ok, sp_ok, "true")
        g3.check("👤 anatomical figures reviewed (spine posterior, heart left, liver right, apices superior)",
                 utils.approved(cfg, "APPROVAL-G3"), "", "APPROVAL-G3", critical=False,
                 detail="figures/orientation/hidden_vs_train_canonical.png")
        g3.tests(utils.run_pytest(cfg, ["test_geometry.py"]))
        RS.assert_modules_unchanged()
        print(g3.write().to_string(index=False))
        (cfg.path("tables") / ("canonical_codes.json" if MODE == "full" else "canonical_codes_smoke.json")).write_text(json.dumps(
            {"canonical_codes": "".join(hidden_codes), "verdict": "PROVISIONAL", "p_majority_wrong": p_wrong,
             "rule_accuracy_lctsc": acc}, indent=2))

# %% [markdown]
# **Interpretation (G3).** The rules are validated on 60 CTs with known orientation. The hidden-test consensus is
# **`LAS`** (axis 0 → patient left, axis 1 → anterior, axis 2 → superior), and the probability that a per-axis
# majority is wrong is far below 10⁻³. The verdict is **PROVISIONAL**, approved by the student (`APPROVAL-G3`) after
# reviewing the figure in §7. Canonical layout = the hidden layout, so the hidden arrays are never re-indexed. LCTSC
# arrays (native `LPS`) are flipped along axis 1 by `geometry.reorient`. Full report: `results/orientation_decision.md`.

# %% [markdown]
# ## 7 EDA & visual QC `[EXPLORATORY]`
#
# **WHAT.**
# - QC gallery for all patients;
# - hidden-test orientation figure;
# - HU histograms per site;
# - two-window comparison;
# - the "equal shape is not alignment" demonstration.
#
# **WHY.** Lab L08: overlay QC is the final check that a mask lies on the correct slice and anatomy. Gate numbers can
# hide a systematic error that the eye sees immediately.
#
# **HOW.** `visualization.three_plane` (radiological display: image right = patient left; aspect ratio from spacing;
# window [−1000, 400] HU; `Lung_L` red, `Lung_R` blue; orientation letters derived from the axis codes). If the anatomy
# contradicts the letters, the codes are wrong.

# %%
# [EXPLORATORY] QC gallery, orientation figure, flip demo, histograms
with RS.section("7", "EDA and visual QC", 3, "EXPLORATORY", requires=["G0", "G1", "G2"]) as S:
    if S.active:
        CANON = tuple(cfg.canonical_codes)
        meta = pd.read_csv(cfg.path("meta_csv"))
        patients = sorted(meta["PatientID"].unique()) if MODE == "full" else list(cfg.smoke_patients)
        for page in range(0, len(patients), 6):
            cases = [dict(pid=p, **dataset.load_case(cfg, p, CANON, purpose="qc")) for p in patients[page:page + 6]]
            savefig(visualization.qc_gallery_page(cases, CANON, "QC gallery: Lung_L red, Lung_R blue (window [−1000, 400] HU)"),
                    f"qc/qc_gallery_{MODE}_{page // 6 + 1:02d}.png")
        hp = [p for p in inference.hidden_folders(cfg) if (p / cfg.hidden_ct_name).exists()]
        fig, axs = plt.subplots(len(hp) + 1, 3, figsize=(9, 3 * (len(hp) + 1)))
        d = dataset.load_case(cfg, patients[0], CANON, purpose="qc")
        visualization.three_plane(axs[0], d["image_hu"], CANON, d["spacing"], masks=[(d["lung"], "lime")],
                                  title=f"TRAIN {patients[0]}")
        for r, p in enumerate(hp, start=1):
            arr, sp = preprocessing.load_hidden_ct(cfg, p)
            visualization.three_plane(axs[r], arr.astype(np.float32), CANON, sp, title=f"HIDDEN {p.name}")
        fig.suptitle(f"Orientation check: hidden arrays displayed assuming codes {''.join(CANON)}", fontsize=9)
        savefig(fig, f"orientation/hidden_vs_train_canonical_{MODE}.png")
        flipped = d["lung"][:, :, ::-1]; lrf = d["lung"][::-1]
        flip = dict(patient=patients[0], shape=list(flipped.shape), dice_si_flip=metrics.dice_binary(flipped, d["lung"]),
                    dice_lr_flip=metrics.dice_binary(lrf, d["lung"]))
        (cfg.path("tables") / f"flip_demo_{MODE}.json").write_text(json.dumps(flip))
        print("equal shapes, different alignment:", flip)
        per_site = {}
        for site in ("S1", "S2", "S3"):
            vals = [dataset.load_case(cfg, p, purpose="qc") for p in [p for p in patients if f"-{site}-" in p][:4]]
            if vals:
                per_site[site] = np.concatenate([v["image_hu"][v["lung"] > 0][::50] for v in vals])
        savefig(visualization.hu_histograms(per_site), f"eda/hu_hist_lung_per_site_{MODE}.png")
        k = int(np.argwhere(d["lung"])[:, 2].mean())
        savefig(visualization.two_windows(geometry.reorient(d["image_hu"], CANON, visualization.DISPLAY_CODES)[:, :, k].T),
                f"eda/two_windows_{MODE}.png")

# %% [markdown]
# **Interpretation (§7).** In the orientation figure the spine is at the bottom of every axial view (posterior), the
# heart is on the image right (patient left), the liver dome lies under the image-left (patient right) hemidiaphragm in
# the coronal view, and the apices are at the top, for the training case and for every hidden case. An identically
# shaped but flipped mask is badly wrong (Dice printed above, `results/tables/flip_demo_full.json`). Shape equality
# therefore says nothing about alignment.

# %% [markdown]
# ## 8 CT preprocessing & normalisation (→ G4) `[DATA PREPARATION]` `[QC GATE]`
#
# **WHAT.** One input-only function, `preprocessing.preprocess_ct(ct_hu, spacing, codes, cfg) → (x, GridMapping)`,
# used for training, validation, the internal test and the hidden test, together with its exact inverse
# `restore_to_grid(score, mapping)`.
#
# **WHY.** The assignment requires identical intensity preprocessing everywhere and a mask on the delivered grid, so
# every geometric operation must be recorded and invertible. Physics: HU is a calibrated attenuation scale (water 0,
# air −1000), so a *fixed* window keeps intensities comparable across scanners, unlike per-volume z-scoring.
# Windowing selects information; normalisation rescales it (Lab L08).
#
# **HOW.**
# 1. Reorient to the canonical codes (identity for the hidden test).
# 2. Clip HU to [−1024, 1000]: exactly the range of the hidden release (Q4 default).
# 3. Body mask (> −500 HU → opening → largest component → per-slice hole filling) → bounding box + 10 mm margin → crop.
#    Lab L10 seeds the body with soft tissue in [−100, 100] HU and uses it for cleanup only. The −500 HU threshold also
#    includes fat and is more robust at the skin. It is input-only.
# 4. Resample to ≈ 2 × 2 × 3 mm with trilinear interpolation, explicit output shape
#    $n_\text{out}=\mathrm{round}(n_\text{in}s/t)$ and the centre-aligned map $c=(o+½)z-½$ with $z=n_\text{in}/n_\text{out}$.
#    The exact inverse is $o=(c+½)/z-½$. This is `ndi.affine_transform`, i.e. `map_coordinates` with an affine
#    coordinate map and no `zoom` rounding.
# 5. Window [−1000, 400] HU → [0, 1].
# 6. Pad (0 = air) to a multiple of 16 and to at least the patch size.
# 7. Quantise to float16. The cache stores float16, so training and inference see bit-identical inputs.
#
# Verified by G4:
# - round trip on all 36 development patients (the *preprocessing resolution ceiling*);
# - asymmetric phantom with unusual axis codes (exact identity);
# - crop safety on all 60 patients;
# - training path = inference path;
# - `tests/test_preprocessing.py`.

# %%
# [DATA PREPARATION] the single preprocessing function (shown, not re-typed)
print(inspect.getsource(preprocessing.preprocess_ct))
print(inspect.getsource(preprocessing.restore_to_grid))

# %%
# [QC GATE] G4
with RS.section("8", "Preprocessing verification (G4)", 4, "QC GATE", requires=["G0", "G1", "G2", "G3"],
                approvals=["APPROVAL-G3"]) as S:
    if S.active:
        CANON = tuple(cfg.canonical_codes)
        meta = pd.read_csv(cfg.path("meta_csv"))
        all_p = sorted(meta["PatientID"].unique())
        dev = [p for p in all_p if p.startswith("LCTSC-Train-")] if MODE == "full" else list(cfg.smoke_patients)
        rt_rows = []
        for pid in dev:
            d = dataset.load_case(cfg, pid, purpose="qc")
            gm, _ = preprocessing.compute_mapping(d["image_hu"], d["spacing"], tuple(str(c) for c in d["axis_codes"]), cfg)
            back = preprocessing.restore_to_grid(preprocessing.forward_label(d["lung"], gm).astype(np.float32), gm) >= 0.5
            sp = np.asarray(d["spacing"])
            shift = float(np.linalg.norm((np.argwhere(d["lung"]).mean(0) - np.argwhere(back).mean(0)) * sp))
            rt_rows.append(dict(PatientID=pid, dice_roundtrip=metrics.dice_binary(back, d["lung"]), centroid_shift_mm=shift,
                                eff_spacing=str(tuple(np.round(gm.effective_spacing, 3))), resampled_shape=str(gm.resampled_shape)))
        rtdf = pd.DataFrame(rt_rows); rtdf.to_csv(cfg.path("tables") / f"g4_roundtrip_{MODE}.csv", index=False)
        print(rtdf.describe().round(4).to_string())
        g4 = utils.gate(cfg, "G4")
        g4.check("round-trip Dice ≥ 0.99 per patient (resolution ceiling, target)",
                 bool((rtdf.dice_roundtrip >= cfg.roundtrip_target_dice).all()),
                 f"mean {rtdf.dice_roundtrip.mean():.4f}, min {rtdf.dice_roundtrip.min():.4f}, max {rtdf.dice_roundtrip.max():.4f}",
                 f"≥ {cfg.roundtrip_target_dice} (target)", critical=False,
                 detail="below target: " + ",".join(rtdf.PatientID[rtdf.dice_roundtrip < cfg.roundtrip_target_dice]))
        tv = min(cfg.target_spacing)
        g4.check("centroid shift < 1 target voxel (mapping-bug detector)", bool((rtdf.centroid_shift_mm < tv).all()),
                 f"max {rtdf.centroid_shift_mm.max():.3f} mm", f"< {tv} mm")
        ph = preprocessing.phantom_test(cfg)
        g4.check("asymmetric phantom: identity-spacing nearest round trip exact", ph["identity_exact"], ph["identity_exact"],
                 "exact equality")
        g4.check("asymmetric phantom: octant centroids < 1 target voxel", ph["max_centroid_shift_mm"] < ph["target_voxel_mm"],
                 f"{ph['max_centroid_shift_mm']:.3f} mm", f"< {ph['target_voxel_mm']} mm")
        crop_rows = []
        for pid in (all_p if MODE == "full" else dev):
            d = dataset.load_case(cfg, pid, CANON, purpose="qc")
            gm, _ = preprocessing.compute_mapping(d["image_hu"], d["spacing"], CANON, cfg)
            lo, hi = np.asarray(gm.crop_lo), np.asarray(gm.crop_hi)
            pts = np.argwhere(d["lung"])
            crop_rows.append(dict(PatientID=pid,
                                  lung_outside_crop=int(d["lung"].sum() - d["lung"][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].sum()),
                                  min_margin_mm=float((np.minimum(pts.min(0) - lo, hi - 1 - pts.max(0)) * d["spacing"]).min())))
        cdf = pd.DataFrame(crop_rows); cdf.to_csv(cfg.path("tables") / f"g4_crop_safety_{MODE}.csv", index=False)
        g4.check("body crop never cuts annotated lung", bool((cdf.lung_outside_crop == 0).all()),
                 f"{int(cdf.lung_outside_crop.sum())} voxels outside; min margin {cdf.min_margin_mm.min():.1f} mm",
                 f"0 voxels ({len(cdf)} patients)")
        d = dataset.load_case(cfg, dev[0], purpose="qc")
        x_train = dataset.prep_case(cfg, dev[0], (0, 0, 0), "qc")["x"]          # training path (cache, float16)
        d2 = dataset.load_case(cfg, dev[0], CANON, purpose="qc")                 # inference path: canonical int16 + codes
        x_inf, _ = preprocessing.preprocess_ct(d2["image_hu"], d2["spacing"], CANON, cfg)
        diff = float(np.abs(x_train - x_inf).max())
        g4.check("training-path (cached) and inference-path preprocessing identical", diff == 0, f"max |Δ| = {diff}", "0")
        g4.tests(utils.run_pytest(cfg, ["test_preprocessing.py"]))
        RS.assert_modules_unchanged()
        print(g4.write().to_string(index=False))
        worst = rtdf.nsmallest(3, "dice_roundtrip").PatientID.tolist()
        fig, axs = plt.subplots(3, 3, figsize=(9, 9))
        for r, pid in enumerate(worst):
            d = dataset.load_case(cfg, pid, CANON, purpose="qc")
            gm, _ = preprocessing.compute_mapping(d["image_hu"], d["spacing"], CANON, cfg)
            back = (preprocessing.restore_to_grid(preprocessing.forward_label(d["lung"], gm).astype(np.float32), gm) >= 0.5)
            visualization.three_plane(axs[r], d["image_hu"], CANON, d["spacing"],
                                      masks=[(d["lung"], "lime"), (back.astype(np.uint8), "red")],
                                      title=f"{pid} RT-Dice {metrics.dice_binary(back, d['lung']):.4f}")
        fig.suptitle("G4 round trip, worst 3: original (green) vs restored-from-model-grid (red)", fontsize=9)
        savefig(fig, f"preprocessing/g4_worst3_roundtrip_{MODE}.png")
        savefig(visualization.roundtrip_bars(rtdf, cfg.target_spacing), f"preprocessing/g4_resolution_ceiling_{MODE}.png")
        if MODE == "full":
            utils.log_decision(cfg, "D-SPACING", 4, "Target spacing", "1.5×1.5×3 mm; 2×2×3 mm; native",
                               f"G4 round-trip Dice mean {rtdf.dice_roundtrip.mean():.4f} min {rtdf.dice_roundtrip.min():.4f}; "
                               "MPS conv3d cost ∝ voxels (benchmark §13)", "≈2.0×2.0×3.0 mm (exact zoom n_in/n_out)",
                               "WARN investigation: round-trip Dice is below the 0.99 target only through boundary partial "
                               "volume (centroid shifts < 1 voxel, phantom identity exact, crop safe) — a resolution ceiling, "
                               "not a mapping bug. 1.5 mm in-plane would raise it but costs ≈1.8× voxels per physical field "
                               "of view on MPS; not affordable in the one-day budget (registered as E-SPACING, not run).")
            utils.log_decision(cfg, "D-CROP", 4, "Crop rule", "none; lung-based (uses labels → forbidden); body bbox",
                               f"0 lung voxels cut in {len(cdf)} patients; min margin {cdf.min_margin_mm.min():.1f} mm",
                               "body (> −500 HU) bounding box + 10 mm", "Input-only; runs on unlabeled CT.")
            utils.log_decision(cfg, "D-HUCLIP", 4, "HU clipping", "none; [−1024, 3071]; [−1024, 1000]",
                               "hidden release min −1024 / max 1000 in all 10 cases (G0 inventory)",
                               "clip to [−1024, 1000] before windowing",
                               "Matches the test release; irrelevant inside the [−1000, 400] window except for padding.")
            utils.log_decision(cfg, "D-WINDOW", 4, "Intensity window",
                               "[−1000, 300] (L10 training notebook); [−1000, 400] (L10 viewer)", "Lab L10",
                               "[−1000, 400] HU → [0, 1]", "Covers lung parenchyma to soft tissue on a fixed physical scale.")

# %% [markdown]
# **Interpretation (G4).** The round-trip Dice is the *best achievable* Dice of a perfect model working on the 2 mm grid.
# Its only error source is partial volume at the boundary, so the measured mean/min is the **preprocessing resolution
# ceiling** reported in the presentation. Values slightly below the 0.99 target are a `WARN` (target, not critical): they
# occur in the smallest lungs, where the boundary/volume ratio is largest. The phantom with unusual source codes proves
# that crop, resampling, padding and reorientation are inverted exactly, and the crop never removes lung.

# %% [markdown]
# ## 9 Patient-level split (→ G5) `[DATA PREPARATION]` `[QC GATE]`
#
# **WHAT.**
# - Development = the 36 `LCTSC-Train-*` patients → 27 train / 9 validation (3 validation patients per site, random
#   within site, seed 20261216).
# - Internal test = the 24 `LCTSC-Test-*` patients, untouched until the recipe is frozen (Q1 default).
#
# **WHY.** The assignment requires splitting by source patient before any slicing, patching or augmentation, using the
# challenge's designated training cases, and selecting everything on validation only. Stratifying by site keeps each
# scanner and protocol represented in validation. n = 9 is small: one bad patient moves the mean by about 0.1/9.
#
# **HOW.**
# - `dataset.make_split` → `results/tables/split.json`; `dataset.check_split`.
# - `dataset.guard_internal_test` raises `PermissionError` for any model-related access before
#   `work/frozen_recipe.json` exists, and logs every access to `results/tables/internal_test_access_log.csv`.
# - Tests: `tests/test_dataset.py`.

# %%
# [QC GATE] G5
with RS.section("9", "Patient-level split (G5)", 4, "QC GATE", requires=["G3"], approvals=["APPROVAL-G3"]) as S:
    if S.active:
        meta = pd.read_csv(cfg.path("meta_csv"))
        split = dataset.load_or_make_split(cfg, sorted(meta["PatientID"].unique()))
        chk = dataset.check_split(split)
        g5 = utils.gate(cfg, "G5")
        g5.check("zero patient overlap", chk["overlap"] == 0, chk["overlap"], "0")
        g5.check("every partition contains all 3 sites", chk["all_sites"], chk["all_sites"], "True")
        g5.check("sizes 27 / 9 / 24 with 3 validation patients per site",
                 chk["sizes"] == [27, 9, 24] and chk["val_per_site"] == [3, 3, 3], f"{chk['sizes']} {chk['val_per_site']}",
                 "[27, 9, 24] [3, 3, 3]")
        try:
            frozen = cfg.path("frozen_recipe").exists()
            if not frozen:
                dataset.guard_internal_test(cfg, split["internal_test"][0], "eval")
            guard_ok = frozen
        except PermissionError:
            guard_ok = True
        g5.check("internal-test guard raises before freezing", guard_ok, guard_ok, "PermissionError")
        g5.check("👤 split approved by the student", utils.approved(cfg, "APPROVAL-G5"), utils.approved(cfg, "APPROVAL-G5"),
                 "decision-log row APPROVAL-G5")
        g5.tests(utils.run_pytest(cfg, ["test_dataset.py"]))
        RS.assert_modules_unchanged()
        print(g5.write().to_string(index=False))
        print(json.dumps({k: v for k, v in split.items() if k != "internal_test"}, indent=1))
        if MODE == "full":
            utils.log_decision(cfg, "D-SPLIT", 4, "Patient split", "5-fold CV (time budget); random 27/9; site-stratified 27/9",
                               f"seed {cfg.seed}; val={split['validation']}",
                               "site-stratified 27 train / 9 val; 24 LCTSC-Test internal test",
                               "Assignment: designated training cases; site balance in validation.", status="frozen")

# %% [markdown]
# ## 10 Dataset & loader `[DATA PREPARATION]`
#
# **WHAT.** A RAM cache of model-ready development volumes and a patch sampler. Full volumes are predicted with a
# Gaussian-weighted sliding window.
#
# **WHY.** Lab L10's generator idea is to load only what is needed, here once. The preprocessed volumes (float16 image,
# uint8 label, `GridMapping`) are cached in `work/cache/` under a key that hashes every preprocessing parameter, so a
# stale cache cannot be reused. `num_workers = 0` (D-WORKERS): the sampler runs in the main process, which avoids
# spawn-pickling on macOS, and its cost is measured below. Foreground-centred sampling (p = 0.5) balances lung and
# non-lung context. Random-in-body sampling teaches the network what is *not* lung (bowel gas, trachea, external air).
#
# **HOW.**
# - `dataset.prep_case`, `dataset.PatchSampler` (own RNG, whose state is saved in checkpoints).
# - `evaluation.sliding_window_predict`: step = patch/2, Gaussian weight σ = patch/8, voxel-wise normalisation.
#
# ## 11 Augmentation `[DATA PREPARATION]`
#
# **WHAT.**
# - Synchronised spatial augmentation: rotation ±10° cranio-caudal and ±5° about the other axes; isotropic scaling
#   0.9–1.1. Translation comes from random patch placement.
# - Intensity augmentation: Gaussian noise σ ≤ 15 HU (≈ 0.011 normalised units); mild blur; contrast ±10 % about
#   water; offset ±20 HU. Each transform has probability ≈ 0.3.
#
# **WHY.** Lab L09: with 27 training patients the model must see *plausible* variability — patient positioning, body
# size, scanner noise and calibration drift.
# - **No left–right mirroring:** it would create situs-inversus anatomy (heart on the right), which does not occur in
#   the test population.
# - **No arbitrary HU remapping:** HU is a calibrated physical scale.
#
# **HOW.** `augmentation.augment_patch` applies one affine map defined in **millimetres**, so rotations are rigid in
# physical space despite anisotropic voxels. The CT is interpolated linearly and the mask with nearest neighbour (it
# stays categorical). Samples outside the volume are 0 (= −1000 HU, air), which is physically what lies outside the
# body crop.

# %%
# [DATA PREPARATION] loader timing and augmentation gallery
with RS.section("10-11", "Dataset, loader and augmentation gallery", 4, "DATA PREPARATION", requires=["G4", "G5"],
                approvals=["APPROVAL-G5"]) as S:
    if S.active:
        split = json.loads(dataset.split_path(cfg).read_text())
        pid0 = split["train"][0] if MODE == "full" else dataset.smoke_subset(cfg, split)[0]
        patch_g = (128, 128, 64) if MODE == "full" else cfg.smoke_patch
        c = dataset.prep_case(cfg, pid0, patch_g, "train")
        rng = np.random.default_rng(0)
        centre = np.argwhere(c["y"]).mean(0).astype(int)
        pairs = [(*augmentation.crop_patch(c["x"], c["y"], centre, patch_g), "original")]
        for j in range(3):
            pairs.append((*augmentation.augment_patch(c["x"], c["y"], centre, patch_g, c["mapping"].effective_spacing,
                                                      rng, cfg, force=True), f"augmented #{j + 1}"))
        savefig(visualization.augmentation_gallery(pairs, c["mapping"].effective_spacing),
                f"augmentation/augmentation_gallery_{MODE}.png")
        smp = dataset.PatchSampler([c], patch_g, cfg, augment=True, seed=0)
        t0 = time.time(); [smp.batch(2) for _ in range(10)]
        T_SAMPLE = (time.time() - t0) / 10
        (cfg.path("tables") / f"sampler_timing_{MODE}.json").write_text(json.dumps(dict(patch=list(patch_g),
                                                                                         s_per_batch2=T_SAMPLE)))
        print(f"augmented batch of 2 × {patch_g}: {T_SAMPLE:.3f} s (main process, num_workers=0)")
        if MODE == "full":
            utils.log_decision(cfg, "D-AUG", 4, "Augmentation set", "none; spatial only; + intensity; + LR mirroring (rejected)",
                               "Lab L09; figures/augmentation/augmentation_gallery_full.png",
                               json.dumps({k: v for k, v in json.loads(to_json(cfg)).items() if k.startswith("aug_")}),
                               "Physically plausible: positioning, body size, noise, calibration drift; no mirroring.")
            utils.log_decision(cfg, "D-WORKERS", 4, "DataLoader workers", "0 (main process); spawn workers",
                               f"augmented batch-2 sampling {T_SAMPLE:.3f} s vs MPS iteration (benchmark §13)",
                               "num_workers = 0", "Default per CLAUDE.md §2.2; workers only after a measured speed-up.")

# %% [markdown]
# **Interpretation (§10–11).** In the gallery the mask contour follows the image under every transform, so image and
# mask stay synchronised. Rotated corners are filled with air, as outside the body crop. The sampling cost per batch is
# small compared with an MPS iteration, so main-process loading is not the bottleneck.

# %% [markdown]
# ## 12 3D U-Net `[SETUP]`
#
# **WHAT.** A 4-level residual 3D U-Net (Çiçek et al. 2016; residual blocks as in the Lab L11 notebook) with random
# (Kaiming) initialisation.
#
# **WHY.**
# - The encoder aggregates context ("where am I in the thorax?"), and the decoder restores resolution.
# - Skip connections carry the fine boundary information lost by downsampling.
# - Residual shortcuts ease optimisation of a deep network trained from scratch.
# - **InstanceNorm** instead of BatchNorm: with batches of 1–2 patches, batch statistics are extremely noisy and differ
#   between training and inference. InstanceNorm normalises each patch's own feature maps.
#
# **HOW.** `model.ResUNet3D`:
# - block = 2 × [Conv3d 3³ → InstanceNorm3d(affine) → LeakyReLU(0.01)] + 1×1×1 projection shortcut;
# - downsampling by stride-2 convolution;
# - upsampling by ConvTranspose3d (k = 2, s = 2; passed the MPS smoke test);
# - concatenation skips;
# - 1×1×1 conv → 1 logit (sigmoid applied in the loss and at inference, Lab L11).
#
# Tests: `tests/test_model.py`.

# %%
# [SETUP] architecture source and properties
print(inspect.getsource(model.ResBlock))
m_ = model.ResUNet3D(cfg.base_channels, cfg.levels)
rf = model.receptive_field(cfg.levels)
print(f"trainable parameters {model.n_params(m_):,}; channels per level {m_.ch}")
print("encoder feature maps for a 128×128×64 patch:", m_.feature_shapes((128, 128, 64)))
print(f"theoretical receptive field {rf} voxels = {tuple(rf * s for s in cfg.target_spacing)} mm per axis")
del m_

# %% [markdown]
# ## 13 Initialisation, shapes, MPS benchmark, overfit test (→ G6) `[QC GATE]` `[TRAINING]`
#
# **WHAT.** Shape tests, a memory/time benchmark grid on MPS, a sliding-window inference benchmark and a one-patient
# overfit experiment.
#
# **WHY.** On a 24 GB unified-memory laptop shared with macOS, the patch/batch/width choice is a measurement, not a
# guess. The voxel count per iteration decides how many iterations fit the time budget. The overfit test proves the
# *pipeline is learnable* (labels aligned, loss correct, optimiser working); it does not prove the model generalises.
#
# **HOW.** `model.benchmark_config`, for each configuration in `cfg.bench_grid`:
# - 3 warm-up + 20 timed iterations of forward + backward + AdamW step, with `torch.mps.synchronize()` before each
#   timestamp;
# - `current_allocated_memory` and `driver_allocated_memory` sampled after forward, backward and step. MPS has no peak
#   counter, so peak = the maximum of the samples.
#
# Selection rule (`model.select_config`, D-ARCH):
# 1. peak driver memory ≤ 12 GB − 20 % headroom;
# 2. ≥ 12 000 training patches within the budget;
# 3. then the largest physical field of view;
# 4. then batch 2 over batch 1.
#
# Then `training.overfit_experiment`.
#
# ## 14 Losses & metrics `[SETUP]`
#
# **Loss** (`losses.dice_bce_loss`): $\mathcal L = 0.5\,(1-\text{SoftDice}_{\varepsilon=10^{-5}}) + 0.5\,\text{BCE}$,
# with batch-level soft Dice. Soft Dice (Lab L11) optimises overlap directly and is insensitive to the large
# background fraction. BCE gives well-behaved per-voxel gradients early on, when soft Dice is flat.
#
# The *evaluation* Dice differs: it is binarised, has no ε, and is computed once per patient on the full delivered
# grid, then averaged over patients. In the assignment's worked example, per-patient Dice of 1 and 0 average to 0.5,
# whereas pooling voxels would give 200/210 ≈ 0.952 and hide the failure.
#
# **Metrics** (`metrics`; Taha & Hanbury 2015 recommend combining overlap and distance):
# - sensitivity, precision, volumetric similarity;
# - HD95 = max(P95 d(∂P→∂G), P95 d(∂G→∂P)) in mm;
# - ASSD = (Σd(∂P→∂G) + Σd(∂G→∂P)) / (|∂P| + |∂G|) in mm.
#
# Surfaces are 6-connected boundaries, and spacing is in array-axis order. Undefined values are NaN with a reason
# flag. Known-answer tests: `tests/test_metrics.py`.

# %%
# [QC GATE] G6 — benchmark, overfit, time estimate
SEL = None
with RS.section("12-14", "Model, benchmark, overfit test, metrics (G6)", 5, "QC GATE", requires=["G4", "G5"],
                approvals=["APPROVAL-G5"]) as S:
    if S.active:
        g6 = utils.gate(cfg, "G6")
        ops = pd.read_csv(cfg.path("tables") / "device_smoke_test.csv")
        g6.check("every required operator OK on MPS", bool((ops.status == "OK").all()),
                 f"{int((ops.status == 'OK').sum())}/{len(ops)} OK", "all OK or replaced")
        mm_ = model.ResUNet3D(cfg.base_channels, cfg.levels).to(DEVICE)
        shapes_ok = all(tuple(mm_(torch.zeros(s, device=DEVICE)).shape) == s for s in ((1, 1, 64, 64, 32), (2, 1, 96, 96, 48)))
        g6.check("forward shape tests on MPS", shapes_ok, shapes_ok, "output shape == input shape")
        del mm_
        if DEVICE == "mps":
            torch.mps.empty_cache()
        split = json.loads(dataset.split_path(cfg).read_text())
        T_SAMPLE = json.loads((cfg.path("tables") / f"sampler_timing_{MODE}.json").read_text())["s_per_batch2"]
        if MODE == "full":
            bfile = cfg.path("tables") / "mps_benchmark.csv"
            rows = []
            for bs, patch, base in cfg.bench_grid:
                rows.append(model.benchmark_config(bs, patch, base, cfg.levels, cfg.bench_warmup, cfg.bench_timed, DEVICE))
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(bfile, index=False)
            bench = pd.DataFrame(rows)
            # the measured sampling/augmentation cost (main process) is part of every training iteration
            bench_eff = bench.copy(); bench_eff["t_iter_median_s"] = bench_eff["t_iter_median_s"] + T_SAMPLE * bench_eff["batch"] / 2
            SEL, ok = model.select_config(bench_eff, cfg.target_spacing, cfg.train_budget_h, cfg.budget_safety,
                                          cfg.mem_budget_gb, cfg.mem_headroom, cfg.min_train_patches, cfg.base_channels)
            print(ok[["config_id", "t_iter_median_s", "peak_GB", "fov_cm3", "patches_in_budget"]].to_string(index=False))
            limit = cfg.mem_budget_gb * (1 - cfg.mem_headroom)
            g6.check("benchmark present; selected configuration within budget with ≥ 20 % headroom",
                     SEL["peak_GB"] <= limit, f"{SEL['config_id']}: {SEL['peak_GB']:.2f} GB, {SEL['t_iter_s']:.2f} s/it "
                     f"(incl. sampling)", f"≤ {limit:.1f} GB")
            savefig(visualization.benchmark_plot(ok, limit), "model/mps_benchmark.png")
            # sliding-window inference benchmark on the largest hidden-test model grid (synthetic content)
            shp = []
            for p in [p for p in inference.hidden_folders(cfg) if (p / cfg.hidden_ct_name).exists()]:
                arr, sp_ = preprocessing.load_hidden_ct(cfg, p)
                shp.append(preprocessing.compute_mapping(arr, sp_, cfg.canonical_codes, cfg, SEL["patch"])[0].padded_shape)
            big = tuple(int(v) for v in np.max(np.array(shp), 0))
            msel = model.ResUNet3D(SEL["base"], SEL["levels"]).to(DEVICE)
            xs = np.random.default_rng(0).random(big).astype(np.float32)
            t0 = time.time(); evaluation.sliding_window_predict(msel, xs, SEL["patch"], DEVICE, cfg.sw_overlap)
            SEL["t_infer_largest_s"] = time.time() - t0; SEL["largest_model_grid"] = list(big)
            print(f"sliding-window inference on {big}: {SEL['t_infer_largest_s']:.1f} s")
            del msel
            torch.mps.empty_cache()
        else:
            g6.skip("benchmark present; selected configuration within budget", "≤ budget", "SKIPPED (smoke)")
            SEL = dict(config_id="smoke", batch=1, patch=list(cfg.smoke_patch), base=cfg.base_channels, levels=cfg.levels,
                       t_iter_s=float("nan"), peak_GB=float("nan"), t_infer_largest_s=float("nan"))
        (cfg.path("tables") / f"selected_config_{MODE}.json").write_text(json.dumps(SEL, indent=2))
        # overfit experiment
        pid = split["train"][0] if MODE == "full" else dataset.smoke_subset(cfg, split)[0]
        c = dataset.prep_case(cfg, pid, SEL["patch"], "train")
        ref = dataset.load_case(cfg, pid, purpose="train")["lung"]
        ov = training.overfit_experiment(cfg, c, ref, SEL, DEVICE, cfg.overfit_iters if MODE == "full" else cfg.smoke_iters,
                                         eval_every=50 if MODE == "full" else cfg.smoke_iters)
        ov.to_csv(cfg.path("tables") / f"overfit_{MODE}.csv", index=False)
        OVERFIT_DICE = float(ov.full_volume_dice.iloc[-1])
        g6.check("overfit experiment: full-volume Dice > 0.95 (diagnostic target)", OVERFIT_DICE > cfg.overfit_target_dice,
                 f"{OVERFIT_DICE:.4f} after {int(ov.iteration.iloc[-1])} it", f"> {cfg.overfit_target_dice}", critical=False)
        CANON = tuple(cfg.canonical_codes)
        d = dataset.load_case(cfg, pid, CANON, purpose="train")
        src_codes = tuple(str(x) for x in dataset.load_case(cfg, pid, purpose="train")["axis_codes"])
        fig, axs = plt.subplots(1, 3, figsize=(9, 3))
        visualization.three_plane(axs, d["image_hu"], CANON, d["spacing"],
                                  masks=[(d["lung"], "lime"), (geometry.reorient(c["overfit_pred"], src_codes, CANON), "red")],
                                  title=f"overfit {pid} Dice {OVERFIT_DICE:.3f}")
        savefig(fig, f"model/overfit_overlay_{MODE}.png")
        # time estimate (validation = 9 patients × (sliding window + restore))
        if MODE == "full":
            t_val = 9 * (SEL["t_infer_largest_s"] + 6.0)
            PLAN = training.estimate_time(cfg.train_budget_h, SEL["t_iter_s"], cfg.iters_per_epoch, cfg.val_every, t_val)
        else:
            PLAN = dict(budget_h=0.0, epochs=cfg.smoke_epochs, iters_per_epoch=cfg.smoke_iters, val_every=1,
                        est_total_h=float("nan"))
        (cfg.path("tables") / f"training_plan_{MODE}.json").write_text(json.dumps(PLAN, indent=2))
        print("training plan:", PLAN)
        g6.check("👤 training-time estimate presented and budget approved", utils.approved(cfg, "APPROVAL-G6"),
                 f"{PLAN['epochs']} epochs × {PLAN['iters_per_epoch']} it ≈ {PLAN['est_total_h']:.2f} h", "APPROVAL-G6 row",
                 detail="student budget 6 h, auto-start approved once G4–G6 pass")
        g6.tests(utils.run_pytest(cfg, ["test_model.py", "test_metrics.py"]))
        RS.assert_modules_unchanged()
        print(g6.write().to_string(index=False))
        if MODE == "full":
            utils.log_decision(cfg, "D-ARCH", 5, "Architecture, patch and batch", "cfg.bench_grid (results/tables/mps_benchmark.csv)",
                               json.dumps({k: SEL[k] for k in ("config_id", "t_iter_s", "peak_GB", "fov_cm3", "patches_in_budget")}),
                               f"ResUNet3D base {SEL['base']}, {SEL['levels']} levels, patch {SEL['patch']}, batch {SEL['batch']}",
                               "Largest FOV meeting memory headroom and ≥ 12k patches within the budget.")
            utils.log_decision(cfg, "D-LOSS", 5, "Loss", "Dice only (L11); BCE only; Dice+BCE", "Lab L11",
                               "0.5·(1−SoftDice_ε=1e-5, batch-level) + 0.5·BCEWithLogits",
                               "Dice for overlap, BCE for stable early gradients.")
            utils.log_decision(cfg, "D-OPTIM", 5, "Optimiser and schedule", "Adam + ReduceLROnPlateau (L11); AdamW + warm-up/cosine",
                               json.dumps(PLAN), f"AdamW lr {cfg.lr}, wd {cfg.weight_decay}, warm-up {cfg.warmup_iters} it, "
                               f"cosine to {cfg.final_lr}, clip {cfg.grad_clip}, float32",
                               "Fixed iteration budget → deterministic schedule; plateau detection on n = 9 is noisy.")

# %% [markdown]
# **Interpretation (G6).**
# - The benchmark table and plot show the memory/time trade-off measured on this M4. The selected configuration is the
#   largest field of view that keeps ≥ 20 % memory headroom and enough iterations in the 6 h budget.
# - The overfit experiment shows whether a single patient can be fitted almost perfectly. It is a learnability check,
#   not evidence of generalisation.
# - The plan converts the measured seconds per iteration (including augmentation) into a number of epochs.

# %% [markdown]
# ## 15 Training configuration `[TRAINING]`
#
# **WHAT.** AdamW (lr 1e-3, weight decay 1e-5); linear warm-up (300 iterations) then cosine decay to 1e-5; gradient
# clipping (norm 1.0); float32; 200 iterations per epoch; checkpoint every epoch; full validation every 2 epochs.
#
# **WHY.**
# - From-scratch training of a normalised U-Net tolerates lr 1e-3.
# - Warm-up avoids the early instability of Adam's second-moment estimates.
# - Cosine decay replaces Lab L11's ReduceLROnPlateau: the budget is a fixed number of iterations, and a plateau
#   scheduler would react to the noisy n = 9 validation Dice.
# - float32, because autocast gave no speed-up on MPS in a scratch test (registered as "not run" for a controlled
#   comparison).
#
# **HOW.** `training.lr_at`, `training.estimate_time`:
# $T = N_\text{iter}t_\text{iter} + N_\text{val}t_\text{val} + N_\text{ckpt}t_\text{ckpt}$.
# Checkpoint selection uses **mean validation Dice only** (9 validation patients, original LCTSC grid).
#
# ## 16 Training `[TRAINING]`
#
# **WHAT.** `training.train`: resumable loop, epoch log `work/logs/train_<mode>_epochs.csv`, `last.pt` every epoch and
# `best.pt` at the highest mean validation Dice.
#
# **WHY.** A laptop job can be interrupted (sleep, crash). Resuming from `last.pt` restores model, optimiser, epoch and
# sampler RNG state. The run is executed under `caffeinate -i`.

# %%
# [TRAINING] training run
CKPT = cfg.path("checkpoints") / MODE
with RS.section("15-16", "Training", 6, "TRAINING", requires=["G6"], approvals=["APPROVAL-G6"]) as S:
    if S.active:
        split = json.loads(dataset.split_path(cfg).read_text())
        SEL = json.loads((cfg.path("tables") / f"selected_config_{MODE}.json").read_text())
        PLAN = json.loads((cfg.path("tables") / f"training_plan_{MODE}.json").read_text())
        ov = pd.read_csv(cfg.path("tables") / f"overfit_{MODE}.csv")
        if MODE == "full" and ov.full_volume_dice.iloc[-1] <= cfg.overfit_target_dice and not utils.approved(cfg, "APPROVAL-OVERFIT"):
            raise RuntimeError("overfit target missed: continuing needs the student's approval (APPROVAL-OVERFIT)")
        if MODE == "full":
            train_ids, val_ids = split["train"], split["validation"]
        else:
            sub = dataset.smoke_subset(cfg, split); train_ids, val_ids = sub[:4], sub[4:]
            for f in CKPT.glob("*.pt"):
                f.unlink()                                                     # smoke always starts fresh
        t0 = time.time()
        train_cases = [dataset.prep_case(cfg, p, SEL["patch"], "train") for p in train_ids]
        val_cases = [dataset.prep_case(cfg, p, SEL["patch"], "eval") for p in val_ids]
        for c in val_cases:
            c["ref"] = dataset.load_case(cfg, c["pid"], purpose="eval")["lung"]
        print(f"RAM cache: {len(train_cases)} train + {len(val_cases)} val volumes, "
              f"{dataset.cache_size_gb(train_cases + val_cases):.2f} GB, built in {time.time() - t0:.0f} s")
        res = training.train(cfg, train_cases, val_cases, SEL, PLAN, DEVICE, CKPT,
                             cfg.path("logs") / f"train_{MODE}_epochs.csv")
        print("training finished:", res)
        del train_cases

# %% [markdown]
# ## 17 Learning curves `[VALIDATION]`
#
# **WHAT.** Training loss, validation loss (fixed non-augmented patches), mean and minimum validation Dice, and the
# learning rate versus iteration.
#
# **WHY.**
# - Overfitting shows as validation loss rising while training loss falls.
# - Underfitting shows as both still decreasing at the end of the budget.
# - The *minimum* validation Dice reveals single-patient failures that the mean hides.
#
# **HOW.** `visualization.learning_curves` on the epoch log.

# %%
# [VALIDATION] learning curves
with RS.section("17", "Learning curves", 6, "VALIDATION", requires=["G6"], approvals=["APPROVAL-G6"],
                files=[cfg.path("logs") / f"train_{MODE}_epochs.csv"]) as S:
    if S.active:
        lg = pd.read_csv(cfg.path("logs") / f"train_{MODE}_epochs.csv")
        savefig(visualization.learning_curves(lg), f"training/learning_curves_{MODE}.png")
        print(lg.tail(6).round(4).to_string(index=False))

# %% [markdown]
# ## 18 Patient-level validation `[VALIDATION]`
#
# **WHAT.** The selected checkpoint (`best.pt`, highest mean validation Dice) evaluated per validation patient on the
# original LCTSC grid: Dice, sensitivity, precision, volumetric similarity, HD95 and ASSD (mm).
#
# **WHY.** The assignment asks for per-patient Dice with its mean and spread. With n = 9, the bootstrap 95 % CI over
# patients (10 000 resamples) shows how far the mean could move with a different validation sample. It is wide by
# construction.
#
# **HOW.** `evaluation.eval_cases`: sliding window → `restore_to_grid` → threshold 0.5 (the default before §20) →
# metrics with native spacing (asserted against the affine). Then `evaluation.summarise`.
#
# ## 19 Qualitative analysis `[VALIDATION]`
#
# **WHAT.** Best, median and worst validation cases, with FP (yellow) and FN (magenta) maps on the slices with the
# most errors. **WHY.** Failure modes are classified with the Lab L11 list: boundary leakage, collapsed/tumour lung,
# trachea/bronchi, apex/base, FOV truncation, fragmentation. **HOW.** `visualization.three_plane`,
# `visualization.display_levels`.

# %%
# [VALIDATION] validation report and qualitative analysis
VAL_PROBS = {}
with RS.section("18-19", "Validation report and qualitative analysis", 6, "VALIDATION", requires=["G6"],
                approvals=["APPROVAL-G6"], files=[CKPT / "best.pt"]) as S:
    if S.active:
        split = json.loads(dataset.split_path(cfg).read_text())
        SEL = json.loads((cfg.path("tables") / f"selected_config_{MODE}.json").read_text())
        val_ids = split["validation"] if MODE == "full" else dataset.smoke_subset(cfg, split)[4:]
        val_cases = [dataset.prep_case(cfg, p, SEL["patch"], "eval") for p in val_ids]
        net = evaluation.load_model(CKPT / "best.pt", DEVICE)
        vdf, VAL_PROBS = evaluation.eval_cases(cfg, net, val_cases, SEL["patch"], cfg.threshold, False, "eval", DEVICE,
                                               keep_probs=True)
        vdf.to_csv(cfg.path("tables") / f"validation_per_patient_{MODE}.csv", index=False)
        summ = pd.DataFrame({m: evaluation.summarise(vdf, m, cfg.bootstrap_n)
                             for m in ("dice", "hd95_mm", "assd_mm", "sensitivity", "precision", "vs")}).T
        summ.to_csv(cfg.path("tables") / f"validation_summary_{MODE}.csv")
        print(vdf[["PatientID", "site", "dice", "hd95_mm", "assd_mm", "sensitivity", "precision", "vs", "flags"]].round(4)
              .to_string(index=False))
        print(summ.round(4).to_string())
        print(vdf.groupby("site")[["dice", "hd95_mm"]].agg(["mean", "min"]).round(4).to_string())
        savefig(visualization.dice_strip(vdf, f"Validation Dice per patient (n = {len(vdf)}, threshold 0.5)", cfg.bootstrap_n),
                f"results/validation_dice_strip_{MODE}.png")
        CANON = tuple(cfg.canonical_codes)
        order = vdf.sort_values("dice").PatientID.tolist()
        picks = [("worst", order[0]), ("median", order[len(order) // 2]), ("best", order[-1])]
        fig, axs = plt.subplots(3, 3, figsize=(10, 10))
        for r, (lab_, pid) in enumerate(picks):
            d = dataset.load_case(cfg, pid, CANON, purpose="eval")
            src_codes = tuple(str(x) for x in dataset.load_case(cfg, pid, purpose="eval")["axis_codes"])
            pred = geometry.reorient((VAL_PROBS[pid] >= cfg.threshold).astype(np.uint8), src_codes, CANON)
            fp = ((pred > 0) & (d["lung"] == 0)).astype(np.uint8); fn = ((pred == 0) & (d["lung"] > 0)).astype(np.uint8)
            visualization.three_plane(axs[r], d["image_hu"], CANON, d["spacing"],
                                      masks=[(d["lung"], "lime"), (pred, "red"), (fp, "yellow"), (fn, "magenta")],
                                      levels=visualization.display_levels(CANON, fp | fn),
                                      title=f"{lab_} {pid} Dice {vdf.set_index('PatientID').dice[pid]:.4f}")
        fig.suptitle("Validation: reference green, prediction red, FP yellow, FN magenta (slices with most errors)", fontsize=9)
        savefig(fig, f"results/validation_best_median_worst_{MODE}.png")

# %% [markdown]
# ## 20 Controlled improvements (ablations) and calibration `[VALIDATION]`
#
# **WHAT.** Post-hoc choices that need no retraining, selected on the 9 validation patients only:
# - threshold 0.3–0.7;
# - post-processing (keep the largest 2 components, each ≥ 1 % of the predicted volume).
#
# Calibration: reliability diagram and ECE of voxel scores inside the body mask (Guo et al. 2017).
#
# **WHY.** The threshold and the post-processing must be frozen *before* the internal and hidden tests (assignment).
# Guo et al. study classification networks. Applying their reliability diagram to segmentation voxels is a *check*:
# a sigmoid output is not automatically a calibrated probability, and voxels are not independent samples.
#
# **HOW.** `evaluation.threshold_post_sweep`, `evaluation.select_threshold_post`. The rules were fixed before
# looking:
# - keep 0.5 unless another threshold improves the mean validation Dice by > 0.002;
# - adopt post-processing only if it raises the mean without lowering any patient by > 0.005.
#
# Retraining ablations (window, augmentation off, 1.5 mm spacing, 5-fold CV, autocast) did not fit the one-day time
# budget. They are registered as **not run** in `results/experiments.csv` and never discussed as results.

# %%
# [VALIDATION] threshold / post-processing selection and calibration
with RS.section("20", "Controlled improvements and calibration", 6, "VALIDATION", requires=["G6"],
                approvals=["APPROVAL-G6"], files=[CKPT / "best.pt"]) as S:
    if S.active:
        assert VAL_PROBS, "§18 must run in the same kernel (validation scores are kept in memory)"
        refs = {p: dataset.load_case(cfg, p, purpose="eval") for p in VAL_PROBS}
        ab = evaluation.threshold_post_sweep(cfg, VAL_PROBS, {p: r["lung"] for p, r in refs.items()})
        ab.to_csv(cfg.path("tables") / f"ablation_threshold_post_{MODE}.csv", index=False)
        print(ab.drop(columns="per_patient").round(5).to_string(index=False))
        THR, POST = evaluation.select_threshold_post(ab, cfg.threshold)
        print(f"selected threshold {THR}, post-processing {POST}")
        rel = evaluation.calibration(cfg, VAL_PROBS, refs)
        savefig(visualization.reliability_plot(rel), f"results/calibration_reliability_{MODE}.png")
        print(f"ECE (10 bins, body voxels, 1/20 subsample) = {rel['ece']:.4f}; voxels per bin {rel['count'].astype(int).tolist()}")
        (cfg.path("tables") / f"postproc_selection_{MODE}.json").write_text(json.dumps(dict(threshold=THR, postprocess=POST,
                                                                                             ece=rel["ece"])))
        if MODE == "full":
            base = ab[(ab.threshold == cfg.threshold) & (~ab.postprocess)].iloc[0]
            a = ab[(ab.threshold == THR) & (~ab.postprocess)].iloc[0]; b = ab[(ab.threshold == THR) & ab.postprocess].iloc[0]
            utils.register_experiment(cfg, "E-THR", "threshold sweep 0.3–0.7 (validation)", "run",
                                      f"selected {THR}; mean Dice at 0.5 = {base.mean_dice:.4f}", "indicative; same checkpoint")
            utils.register_experiment(cfg, "E-POST", "largest-2-components post-processing on/off (validation)", "run",
                                      f"off {a.mean_dice:.4f} / on {b.mean_dice:.4f} → {'adopted' if POST else 'not adopted'}",
                                      "indicative; same checkpoint")
            for eid, desc in (("E-WINDOW", "window [−1000, 300] vs [−1000, 400] (retraining)"),
                              ("E-AUG", "augmentation off vs on (retraining)"),
                              ("E-SPACING", "1.5 mm vs 2.0 mm in-plane spacing (retraining)"),
                              ("E-CV5", "5-fold cross-validation"), ("E-AUTOCAST", "float16 autocast controlled comparison"),
                              ("E-HOLEFILL", "hole-filling post-processing"), ("E-3DRENDER", "marching-cubes 3D renders")):
                utils.register_experiment(cfg, eid, desc, "not run", "", "did not fit the one-day deadline / time budget")
            utils.log_decision(cfg, "D-THRESHOLD", 6, "Inference threshold", "0.3–0.7",
                               ab.drop(columns="per_patient").round(5).to_json(orient="records"), f"{THR}",
                               "Validation only; 0.5 unless > 0.002 mean-Dice gain.")
            utils.log_decision(cfg, "D-POST", 6, "Post-processing", "none; largest 2 components ≥ 1 %",
                               f"validation off {a.mean_dice:.4f} / on {b.mean_dice:.4f}",
                               "largest-2-components" if POST else "none",
                               "Validation only; must not hurt any patient by > 0.005.")
            utils.log_decision(cfg, "D-CHECKPOINT", 6, "Checkpoint", "last.pt; best.pt (max mean validation Dice)",
                               f"validation mean Dice {vdf.dice.mean():.4f}", "best.pt", "Selection by validation only.")

# %% [markdown]
# ## 21 Final selection & freezing → internal test (→ G7) `[VALIDATION]` `[INTERNAL TEST]`
#
# **WHAT.** `inference.write_frozen_recipe` writes `work/frozen_recipe.json` and its committed copy
# `results/frozen_recipe.json`. The recipe holds the checkpoint SHA-256, the effective configuration, threshold,
# post-processing, orientation verdict, git commit and module hashes. The checkpoint is copied to `final.pt`.
# **Then**, only after the student's approval (`APPROVAL-G7`), the 24 internal-test patients are evaluated exactly once.
#
# **WHY.** Freezing before looking at any test result is what makes the internal-test number an honest estimate.
# Nothing is revised after the internal test, and disappointing numbers are reported as they are.
#
# **HOW.** Once the recipe exists, the guard allows `eval` access. G7 checks the access log (no model access before
# freezing, exactly one evaluation run) and that the selection decisions cite validation evidence only.

# %%
# [VALIDATION] freeze the recipe
with RS.section("21a", "Freeze the recipe", 6, "VALIDATION", requires=["G6"], approvals=["APPROVAL-G6"],
                files=[cfg.path("tables") / f"postproc_selection_{MODE}.json"]) as S:
    if S.active:
        sel_pp = json.loads((cfg.path("tables") / f"postproc_selection_{MODE}.json").read_text())
        SEL = json.loads((cfg.path("tables") / f"selected_config_{MODE}.json").read_text())
        orient = dict(canonical_codes="".join(cfg.canonical_codes), verdict="PROVISIONAL",
                      evidence="results/orientation_decision.md; results/gates/gate_G3_full.csv")
        if MODE == "full":
            if cfg.path("frozen_recipe").exists():
                print("recipe already frozen — not rewritten:", cfg.path("frozen_recipe").read_text()[:400])
            else:
                import shutil
                shutil.copy2(CKPT / "best.pt", cfg.path("checkpoints") / "final.pt")
                rec = inference.write_frozen_recipe(cfg, cfg.path("checkpoints") / "final.pt", SEL, sel_pp["threshold"],
                                                    sel_pp["postprocess"], orient, dataset.split_path(cfg))
                print("FROZEN:", json.dumps({k: v for k, v in rec.items() if k not in ("config", "module_hashes")}, indent=1))
        else:
            rec = dict(checkpoint=str((CKPT / "best.pt").relative_to(ROOT)),
                       checkpoint_sha256=utils.sha256_file(CKPT / "best.pt"), model=dict(arch="ResUNet3D", **SEL),
                       threshold=sel_pp["threshold"], postprocess=sel_pp["postprocess"], orientation=orient,
                       config=json.loads(to_json(cfg)))
            (cfg.path("work") / "smoke_frozen_recipe.json").write_text(json.dumps(rec, indent=2))
            print("smoke: recipe written to work/smoke_frozen_recipe.json (pipeline test, not a real freeze)")

# %%
# [INTERNAL TEST] internal test (24 LCTSC-Test patients, once) and G7
with RS.section("21b", "Internal test and G7", 6, "INTERNAL TEST", requires=["G6"],
                approvals=["APPROVAL-G6", "APPROVAL-G7"]) as S:
    if S.active and MODE == "full":
        rec, rcfg = inference.load_frozen_recipe(cfg)
        split = json.loads(dataset.split_path(cfg).read_text())
        out_f = cfg.path("tables") / "internal_test_per_patient.csv"
        if not out_f.exists():                                                  # evaluated exactly once
            net = evaluation.load_model(ROOT / rec["checkpoint"], DEVICE)
            cases = [dataset.prep_case(rcfg, p, rec["model"]["patch"], "eval") for p in split["internal_test"]]
            tdf, _ = evaluation.eval_cases(rcfg, net, cases, rec["model"]["patch"], rec["threshold"], rec["postprocess"],
                                           "eval", DEVICE)
            tdf.to_csv(out_f, index=False)
        tdf = pd.read_csv(out_f)
        summ = pd.DataFrame({m: evaluation.summarise(tdf, m, cfg.bootstrap_n)
                             for m in ("dice", "hd95_mm", "assd_mm", "sensitivity", "precision", "vs")}).T
        summ.to_csv(cfg.path("tables") / "internal_test_summary.csv")
        print(summ.round(4).to_string())
        print(tdf.groupby("site")[["dice", "hd95_mm"]].agg(["mean", "min"]).round(4).to_string())
        savefig(visualization.dice_strip(tdf, "Internal test Dice per patient (n = 24, frozen recipe)", cfg.bootstrap_n),
                "results/internal_test_dice_strip.png")
        g7 = utils.gate(cfg, "G7")
        acc = pd.read_csv(dataset.access_log_path(cfg))
        model_acc = acc[acc.purpose.isin(["train", "eval"])]
        ok_order = bool(model_acc.recipe_frozen.astype(str).eq("True").all())
        g7.check("recipe exists before any model access to internal-test patients", ok_order,
                 f"{len(model_acc)} model accesses; all after freezing = {ok_order}", "all recipe_frozen=True")
        g7.check("exactly one internal-test evaluation run", model_acc.run_id.nunique() == 1,
                 model_acc.run_id.unique().tolist(), "1 run id")
        log = pd.read_csv(cfg.path("results") / "decision_log.csv", dtype=str).fillna("")
        sel_rows = log[log.decision_id.str.match(r"D-(THRESHOLD|POST|ARCH|SPACING|WINDOW|AUG|CHECKPOINT)")]
        g7.check("selection decisions cite validation evidence only",
                 not sel_rows.evidence.str.contains("internal|hidden", case=False).any(), len(sel_rows), "no test evidence")
        g7.check("👤 frozen recipe approved", utils.approved(cfg, "APPROVAL-G7"), "", "APPROVAL-G7 row")
        g7.tests(utils.run_pytest(cfg, []))
        RS.assert_modules_unchanged()
        print(g7.write().to_string(index=False))

# %% [markdown]
# ## 22 Hidden-test inspection `[HIDDEN-TEST INFERENCE]`
#
# **WHAT.** Re-inventory the hidden folders, verify the SHA-256 of every `CT.nii.gz` against the first inventory, and
# display each case in canonical orientation (§7 figure).
#
# **WHY.** The inputs must be unchanged, and any folder lacking a CT must be listed, never silently skipped.
#
# **HOW.** `inference.verify_hidden_hashes`.

# %%
# [HIDDEN-TEST INFERENCE] hash verification
with RS.section("22", "Hidden-test inspection", 7, "HIDDEN-TEST INFERENCE", requires=["G3"]) as S:
    if S.active:
        ok, now = inference.verify_hidden_hashes(cfg)
        missing = [p.name for p in inference.hidden_folders(cfg) if not (p / cfg.hidden_ct_name).exists()]
        print(f"hashes unchanged: {ok}; cases with CT: {len(now)}; missing CT: {missing}")
        assert ok, "hidden CT hashes changed"

# %% [markdown]
# ## 23–24 Full-volume inference and restoration to the delivered grid `[HIDDEN-TEST INFERENCE]`
#
# **WHAT.** `inference.predict_patient(folder) → uint8 mask` with `mask.shape == ct.shape`, using only the CT and the
# frozen recipe. Predictions are staged in `results/predictions/<patient>/lung_mask.npy` and summarised in an approval
# package. In smoke mode they go only to `work/smoke_masks/`, labelled *pipeline test — not predictions*.
#
# **WHY.** The assignment's output contract: same shape, axis order, slice order and voxel correspondence as the
# delivered array; binary uint8; no batch or channel axis; CT-only inference; frozen threshold and post-processing.
#
# **HOW.**
# - The delivered array is used in its on-disk index order, never re-indexed.
# - Spacing comes from the header zooms (array-axis order by the NIfTI standard).
# - `preprocess_ct` with the canonical codes (identity reorientation) → sliding window → `restore_to_grid` (soft score,
#   linear) → threshold → post-processing → `uint8`.

# %%
# [HIDDEN-TEST INFERENCE] staged predictions + approval package
with RS.section("23-24", "Hidden-test inference (staged) and approval package", 7, "HIDDEN-TEST INFERENCE",
                requires=["G3"] + (["G7"] if MODE == "full" else []),
                files=[cfg.path("work") / "smoke_frozen_recipe.json"] if MODE == "smoke" else [cfg.path("frozen_recipe")]) as S:
    if S.active:
        if MODE == "smoke":
            out_dir = cfg.path("smoke_masks")
            for f in out_dir.rglob("*.npy"):
                f.unlink()                                                     # deleted at the start of each smoke run
            rec, rcfg = inference.load_frozen_recipe(cfg, cfg.path("work") / "smoke_frozen_recipe.json")
            limit = 2
            print("SMOKE: pipeline test — NOT predictions; must not inform any decision")
        else:
            out_dir = cfg.path("predictions")
            rec, rcfg = inference.load_frozen_recipe(cfg)
            limit = None
        net = evaluation.load_model(ROOT / rec["checkpoint"], DEVICE)
        pk = inference.stage_predictions(cfg, net, rec, rcfg, DEVICE, out_dir, limit)
        pk.to_csv(cfg.path("tables") / f"hidden_approval_package_{MODE}.csv", index=False)
        print(pk.to_string(index=False))
        fig, axs = plt.subplots(len(pk), 3, figsize=(9, 3 * len(pk)))
        axs = np.atleast_2d(axs)
        for r, pid in enumerate(pk.patient):
            arr, sp = preprocessing.load_hidden_ct(cfg, cfg.path("hidden_dir") / pid)
            visualization.three_plane(axs[r], arr.astype(np.float32), cfg.canonical_codes, sp,
                                      masks=[(np.load(out_dir / pid / cfg.mask_name), "red")], title=pid)
        fig.suptitle(("SMOKE pipeline test — not predictions" if MODE == "smoke" else
                      "Hidden test: frozen-recipe predictions (red) on the delivered grid"), fontsize=9)
        savefig(fig, f"hidden/hidden_predictions_overlays_{MODE}.png")

# %% [markdown]
# ## 25 Mask export (only after explicit approval) `[SUBMISSION]`
#
# **WHAT.** `inference.export_masks` copies each approved mask to `dataset/hidden_test_nifti/<patient>/lung_mask.npy`.
# **WHY.** This is the only permitted write into the hidden folders. **HOW.** The function refuses without the frozen
# recipe, without the `APPROVAL-HIDDEN-WRITE` row, or with changed CT hashes, and it re-verifies the hashes afterwards.

# %%
# [SUBMISSION] export (full mode, approval-gated)
with RS.section("25", "Mask export to hidden-test folders", 7, "SUBMISSION", requires=["G7"],
                approvals=["APPROVAL-G7", inference.APPROVAL_KEY]) as S:
    if S.active and MODE == "full":
        print("written:", inference.export_masks(cfg, cfg.path("predictions")))

# %% [markdown]
# ## 26 Submission validation (→ G8) `[SUBMISSION]`
#
# **WHAT.** `inference.validate_submission` reloads every saved mask and checks the contract per folder, writing
# `results/submission_audit.csv`: exactly one `lung_mask.npy`; shape == CT shape; dtype uint8; values ⊆ {0, 1}; finite;
# ndim 3; non-empty; CT hash unchanged; folder name unchanged. Missing CTs are listed explicitly.

# %%
# [SUBMISSION] validator and G8
with RS.section("26", "Submission validator (G8)", 7, "SUBMISSION", requires=["G7"],
                approvals=["APPROVAL-G7", inference.APPROVAL_KEY]) as S:
    if S.active and MODE == "full":
        audit = inference.validate_submission(cfg)
        print(audit.to_string(index=False))
        g8 = utils.gate(cfg, "G8")
        with_ct = audit[audit.has_ct]
        g8.check("validator PASS for every patient with a CT", bool((with_ct.status == "PASS").all()),
                 f"{int((with_ct.status == 'PASS').sum())}/{len(with_ct)}", "all PASS")
        g8.check("CT hashes unchanged", inference.verify_hidden_hashes(cfg)[0], "", "identical")
        g8.check("missing CTs reported", bool(audit.has_ct.all()), audit.loc[~audit.has_ct, "patient"].tolist(), "none",
                 critical=False)
        g8.check("👤 hidden-test write approved", utils.approved(cfg, inference.APPROVAL_KEY), "", "approval row")
        g8.tests(utils.run_pytest(cfg, []))
        RS.assert_modules_unchanged()
        print(g8.write().to_string(index=False))

# %% [markdown]
# ## 27 Results & limitations `[PRESENTATION]`
#
# Measured numbers are in `results/tables/validation_summary_full.csv` and `results/tables/internal_test_summary.csv`,
# with figures in `figures/results/`. **Hidden test:** no labels exist, so only sanity statistics (volume,
# components, overlays) are reported. There is no hidden-test Dice.
#
# **Limitations.**
# - Only 27 training patients, and one 9-patient validation split (wide CI).
# - Domain shift to NSCLC-Radiomics: large tumours, atelectasis, and possibly a different contour convention for
#   tumour and bronchi (Q5).
# - The orientation of the hidden arrays was established anatomically (PROVISIONAL), not from header codes.
# - MPS non-determinism.
# - The scores are not calibrated probabilities.
# - No clinical validation.
# - Ablations that require retraining were not run.
#
# ## 28 Conclusions & future work `[PRESENTATION]`
#
# One concrete improvement: a 5-fold cross-validated ensemble (5 models, averaged soft scores). It uses all 36
# development patients for training while keeping selection honest, and it reduces variance on out-of-distribution
# cases.

# %%
# [PRESENTATION] run status
RS.write()
print(pd.DataFrame(RS.rows).to_string(index=False))
