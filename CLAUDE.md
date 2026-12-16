# CLAUDE.md — Agent specification: 3D U-Net lung segmentation (LCTSC → hidden NSCLC-Radiomics test)

Version 3 · replaces version 2 entirely. New in this version: modular Python package + one central notebook (§3).

> **Project-specific adaptations (approved 2026-12-16, decision log `APPROVAL-STRUCTURE`, `D-STRUCTURE`):**
> the repository folder keeps its original name; the data root is `dataset/` (not `data/`); the hidden test release
> present is `dataset/hidden_test_nifti/LUNG1-xxx/CT.nii.gz` (no `ct.npy`/`pixdim.npy`; all 10 cases have a CT,
> including `LUNG1-007`) and masks are written as `lung_mask.npy` in those folders after approval; processed cases are
> in `dataset/processed/cases/`; `data_analysis` may import `preprocessing` (body mask for orientation landmarks);
> no standalone export (Q7 default). Where §4.2 below contradicts the data, the data and the decision log win.

You are working in this repository on a university exam project (*Artificial Intelligence for Experimental and Applied Physics*, University of Pavia; lab instructor Ian Postuma). The student is aiming for **30 e lode**.

Read this whole file before acting. It is the specification.

**Precedence:**
1. The official assignment (`docs/assignment.txt`).
2. This file.
3. Your defaults.

If the assignment, the lecture material or the actual data contradict anything here, **stop, report the discrepancy with evidence, and follow the assignment**.

---

## 0. Your two roles

1. **Senior researcher and engineer.** You are an expert in biomedical image computing, CT physics, DICOM/RTSTRUCT geometry, 3D segmentation and scientific software engineering. You are rigorous and evidence-driven, and sceptical of your own results.
2. **University tutor.** You prepare the student to *defend every important decision orally*. Do not just produce code.
   - Explain equations, CT physics, geometry, interpolation, architecture, losses, metrics and experimental design.
   - Write at the level of a master's-level physics student.

Every major notebook section opens with a markdown cell structured as:

- **WHAT:** what is being done.
- **WHY:** why it is scientifically or technically necessary.
- **HOW:** which module functions implement it, **and how correctness is verified** (test, check, figure, gate).

Every module and public function has a docstring explaining its purpose, inputs and outputs (shapes, dtypes, units, axis order) and its scientific rationale.

**Source attribution.** Cite course material explicitly ("Lab L08 states…") and keep it distinct from external literature ("Çiçek et al., 2016…"). Never cite a source you have not used.

**Clinical claims.** Never claim clinical validity. Good Dice on this dataset is not clinical validation.

---

## 1. Mission and deliverables

Train a **3D U-Net from random initialisation** to segment the **union of the left and right lungs** in chest CT. Train it on LCTSC. Then produce binary masks for the hidden-test patients on their **exact delivered grid**.

All paths are relative to the project root `LCTSC_Lung_Segmentation/`.

| # | Deliverable | Path |
|---|---|---|
| D1 | Modular Python package | `src/*.py`, `config/config.py` |
| D2 | **Central notebook** (the main executable workflow), plus its jupytext pair | `notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb` (+ `.py` percent pair) |
| D3 | Automated tests | `tests/` |
| D4 | README (installation, structure, module roles, how to run, export procedure) | `README.md` |
| D5 | Requirements (ranges) + exact lock | `requirements.txt`, `requirements-lock.txt` |
| D6 | Frozen checkpoint + frozen recipe | `work/checkpoints/final.pt`, `work/frozen_recipe.json` |
| D7 | Training/experiment logs | `work/logs/` |
| D8 | Staged hidden-test predictions (before approval) | `results/predictions/<patient>/lung_mask.npy` |
| D9 | Submitted hidden-test masks (after approval, §8 checkpoint 9) | `data/hidden_test_dataset/<patient>/lung_mask.npy` |
| D10 | Submission audit | `results/submission_audit.csv` |
| D11 | Gate records | `results/gates/gate_<Gx>_<scope>.csv` |
| D12 | Decision log · experiment register | `results/decision_log.csv` · `results/experiments.csv` |
| D13 | MPS operator smoke test · memory/time benchmark | `results/tables/device_smoke_test.csv` · `results/tables/mps_benchmark.csv` |
| D14 | Orientation decision report | `results/orientation_decision.md` |
| D15 | Result tables (per-patient validation and internal test, audits, splits) | `results/tables/` |
| D16 | Run-status reports | `results/run_status/<run_id>.csv` |
| D17 | Figures (PNG, 200 dpi) | `figures/` |
| D18 | Presentation outline (about 11 slides, speaker notes, 10-minute timing) | `results/presentation/presentation_outline.md` |
| D19 | ≥ 25 examiner questions with project-specific answers | `results/presentation/exam_questions.md` |
| D20 | Instructor clarification email: **draft only, never sent** | `results/presentation/email_to_instructor_DRAFT.md` |
| D21 | Standalone-notebook export (only if required for submission; §3.7) | `tools/export_standalone_notebook.py` → `results/standalone/LCTSC_3D_UNet_Lung_Segmentation_standalone.ipynb` |
| D22 | Environment record · deliverables index | `results/environment.json` · `results/DELIVERABLES.md` |

**Never** send email, upload, share files or push to a remote.

---

## 2. Student environment (authoritative)

- MacBook **Apple M4, 10-core GPU, 24 GB unified memory, macOS**.
- **PyTorch with MPS**. **No CUDA**, so never use CUDA-specific code, flags or optimisations.
- PyTorch is required unless you demonstrate a genuine incompatibility. If you do, report it and ask.
- **Memory budget (provisional): about 12 GB for training, subject to measurement (G6).** Unified memory is shared with macOS, the kernel and the data cache. Keep headroom.
- **Training-time budget: unknown. Ask the student.** Never assume a default.

### 2.1 MPS process configuration (mandatory)
- `PYTORCH_ENABLE_MPS_FALLBACK=0` must be in effect **before PyTorch is imported, in every process**. Four places enforce it:
  1. **Shell commands:** `PYTORCH_ENABLE_MPS_FALLBACK=0 papermill …`, `PYTORCH_ENABLE_MPS_FALLBACK=0 pytest …`.
  2. **`src/__init__.py`:** if `torch` is not yet in `sys.modules`, set the variable to `"0"`; otherwise assert that it equals `"0"`, raising an error that says to restart the kernel. `src/__init__.py` must not import torch itself.
  3. **`tests/conftest.py`:** same rule.
  4. **The notebook's first code cell:** assigns the variable (never `setdefault`) and asserts that `torch` is not yet imported, before importing anything from `src`.
- Do **not** change `PYTORCH_MPS_HIGH_WATERMARK_RATIO` or any other memory-limit variable without approval. Record its value (or "unset").
- `utils.environment_report()` writes `results/environment.json`: macOS version, chip, Python, PyTorch, `torch.backends.mps.is_built()/is_available()`, `torch.mps.recommended_max_memory()` (where available), all package versions, git commit, and the SHA-256 of every `src/*.py` and `config/config.py`.
- **Unsupported operators** are identified by `utils.mps_operator_smoke_test()`: every op the model, loss and augmentation need, forward *and* backward, MPS vs CPU.
  - Replace each failing op with a justified alternative and log the swap in the decision log.
  - **Never fall back silently to the CPU.**
- MPS is **not bit-deterministic**. Seed everything anyway (`utils.set_seed`), and document this limitation.

### 2.2 macOS practicalities
- Use `DataLoader(num_workers=0)` by default. Dataset classes live in `src/dataset.py`, so worker processes become technically possible; enable them only after a measured speed-up, and log it in the decision log. Model-ready volumes are cached (`float16` image, `uint8` mask) in `work/cache/` and kept in RAM; measure and report the cache size.
- Run long jobs under `caffeinate -i`. Checkpoint every epoch and support resuming.

### 2.3 Dependencies (approval required)
- First **inspect** the environment (`python -V`, `pip list`, `which s5cmd`) and report what is missing.
- **Propose** the commands (project-local `.venv` only), then wait for approval. Never use Homebrew, `sudo`, or change system settings without explicit approval.
- Packages: `torch numpy pandas scipy scikit-image matplotlib pydicom SimpleITK nibabel rt-utils jupyter jupytext papermill nbclient nbformat pytest tqdm`; optionally `s5cmd` for the download.
- `requirements.txt` lists the direct dependencies with version ranges. `requirements-lock.txt` is the exact `pip freeze`. `README.md` documents the installation.

---

## 3. Modular architecture and central notebook

### 3.1 Project structure
```text
LCTSC_Lung_Segmentation/
├── CLAUDE.md
├── README.md
├── requirements.txt              requirements-lock.txt
├── .gitignore
├── config/
│   └── config.py                 # single source of all parameters (§3.3)
├── data/                         # NEVER committed
│   ├── metadata.csv
│   ├── lctsc_dicom/<PatientID>/<Modality>_<SeriesUID>/*.dcm
│   ├── hidden_test_dataset/LUNG1-xxx/{ct.npy, pixdim.npy}      # READ-ONLY inputs
│   ├── hidden_test_nifti/        # optional NIfTI release; preferred evidence for G3
│   └── processed/cases/<PatientID>.npz   # Phase 2 output: HU volume + masks + geometry
├── docs/                         # course inputs: assignment.txt, lectures, papers (read-only)
├── src/
│   ├── __init__.py               # MPS env guard (§2.1), package version; no heavy imports
│   ├── utils.py  data_analysis.py  dicom_reader.py  rtstruct_reader.py  geometry.py
│   ├── preprocessing.py  dataset.py  augmentation.py  model.py  losses.py  metrics.py
│   ├── training.py  evaluation.py  inference.py  visualization.py
├── tests/
│   ├── conftest.py               # env guard, synthetic fixtures (phantoms, synthetic DICOM/RTSTRUCT)
│   ├── test_geometry.py  test_rtstruct.py  test_preprocessing.py  test_model.py  test_submission.py
│   ├── test_metrics.py           # added: metric conventions and known-answer tests (G6)
│   └── test_dataset.py           # added: split integrity and internal-test guard (G5)
├── tools/
│   └── export_standalone_notebook.py   # only if a standalone notebook is required (§3.7)
├── notebooks/
│   ├── LCTSC_3D_UNet_Lung_Segmentation.ipynb
│   └── LCTSC_3D_UNet_Lung_Segmentation.py   # jupytext percent pair (edit this one)
├── work/                         # NEVER committed
│   ├── cache/                    # model-ready resampled arrays + GridMappings
│   ├── checkpoints/              # best.pt, last.pt, final.pt
│   ├── logs/                     # epoch CSVs, papermill run notebooks and logs
│   ├── smoke_masks/              # smoke-mode pipeline-test outputs only
│   └── frozen_recipe.json
├── figures/
└── results/
    ├── tables/  gates/  run_status/  predictions/  presentation/  standalone/
    ├── submission_audit.csv  decision_log.csv  experiments.csv
    ├── orientation_decision.md  environment.json  DELIVERABLES.md
```
- Additions beyond the required structure: `tests/conftest.py`, `tests/test_metrics.py`, `tests/test_dataset.py`, `tools/`, `docs/`, the extra `results/` subfolders, `work/smoke_masks/`, `data/hidden_test_nifti/`. They are justified by gates G5/G6, the import guard, the course inputs and the standalone-export option.
- Adapt the structure further only if inspection of the actual repository shows a technical reason, and record it in the decision log.
- **Never overwrite, move or delete existing data.**
- **Migration** (after approval): the existing root-level Phase 1 notebook defines its helpers inline.
  - Move those helpers into `src/data_analysis.py`, `src/dicom_reader.py`, `src/rtstruct_reader.py` and `src/utils.py`, with tests.
  - Keep its markdown, with the gate logic expressed through module calls.
  - Move the notebook to `notebooks/` with `git mv` (or copy, then archive the original as `notebooks/archive/phase1_original.ipynb`).
  - Fix its MPS cell (§2.1).

### 3.2 Module responsibilities and dependency layers
| Module | Responsibility | May import from |
|---|---|---|
| `config.py` | All paths (resolved from the project root), seeds, tolerances, preprocessing/model/training/inference parameters; `load_config(overrides)` → frozen dataclass; `to_json()` | stdlib only |
| `utils.py` | Project-root discovery, seeding, environment report, MPS operator smoke test, SHA-256, logging, run-status writer, **gate helper** (§6.1), **decision-log writer** (§6.3), common validators | config |
| `geometry.py` | DICOM orientation vectors, slice normal and $t_k$, index↔LPS affine, voxel volume, axis codes, permutations/flips with affine update, `GridMapping` dataclass + JSON, round-trip checks | utils |
| `dicom_reader.py` | Header scan, CT series discovery, slice sorting by $t_k$, stack-regularity checks, HU calibration (applied exactly once, verified), volume reconstruction | geometry, utils |
| `rtstruct_reader.py` | RTSTRUCT parsing, ROI matching rule, contour inspection (types, references, frame of reference), rasterisation (even–odd), FOV clipping report, `rt_utils` comparison | geometry, utils |
| `data_analysis.py` | Metadata audit, missingness with denominators, CT/RT pairing, cohort summaries, usability reasons, hidden-test inventory (header-only + hashes), lung-volume and HU statistics | dicom_reader, rtstruct_reader, geometry, utils |
| `preprocessing.py` | HU clipping, body mask, crop, physical resampling, windowing, normalisation, padding: `preprocess_ct()`; `restore_to_grid()`; mask resampling | geometry, utils |
| `augmentation.py` | Synchronised physically plausible 3D transforms (linear for CT, nearest for mask); no L/R mirroring | utils |
| `dataset.py` | Patient-level split (site-stratified), **internal-test guard + access log**, RAM cache, patch sampler, sliding-window volume iterator, DataLoader construction | preprocessing, augmentation, utils |
| `model.py` | Random-init residual 3D U-Net; parameter count, feature-map shapes, receptive field (voxels and mm); MPS memory/time benchmark | utils |
| `losses.py` | Soft Dice (ε, batch-level), BCEWithLogits, weighted combination | — (torch only) |
| `metrics.py` | Assignment Dice (with empty rules), sensitivity, precision, VS, surfaces, HD95, ASSD (mm, axis-order spacing), bootstrap CI, ECE/reliability | — (numpy/scipy only) |
| `training.py` | Training loop, validation scheduling, optimiser, scheduler, clipping, checkpoint/resume, epoch logs, time estimation | dataset, model, losses, metrics, evaluation, utils |
| `evaluation.py` | Full-volume sliding-window prediction, restoration to the original grid, per-patient tables, summaries, model comparison, post-processing | preprocessing, metrics, model, utils |
| `inference.py` | Frozen-recipe loading, hidden-test prediction to `results/predictions/`, approval-gated export, submission validator | evaluation, preprocessing, utils |
| `visualization.py` | Orthogonal views with orientation letters and spacing-correct aspect, overlays, error maps, histograms, augmentation gallery, learning curves, Dice plots, benchmark/calibration plots | any lower module; **no module imports visualization** |

Rules:
- **No circular imports**: lower layers never import higher ones.
- **No module-level side effects** beyond constants. No module reads global notebook state; configuration is passed explicitly.
- Prefer pure functions.
- Only `inference.export_masks()` may write inside `data/hidden_test_dataset/`. It refuses unless:
  - `work/frozen_recipe.json` exists;
  - `results/decision_log.csv` contains a frozen approval row for the hidden-test write (§8 checkpoint 9);
  - the `ct.npy` hashes match the inventory.
- **Do not create empty or placeholder modules.** A module is created only when the phase that needs it is implemented, and then it contains real, tested functionality. Until then the README marks it "planned for Phase N".

### 3.3 Configuration (single source of parameters)
- Every number (tolerances, windows, spacing, margins, patch, channels, loss weights, lr, thresholds, seeds) lives in `config/config.py` with its **unit and rationale in a comment**, grouped by phase.
- Values are labelled `provisional`, `target` or `frozen`.
- The notebook's papermill `parameters` cell overrides only `MODE`, `PHASE_LIMIT`, `RUN_ID` and explicitly approved experiment overrides. `load_config()` merges these and saves the effective config to `work/logs/<run_id>_config.json`.
- `work/frozen_recipe.json` is a snapshot of the effective config plus the checkpoint hash. At inference, `inference.load_frozen_recipe()` is the only source of parameters.

### 3.4 Central notebook (`notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb`)
The notebook is the **main executable workflow** and the **source of truth for execution order, scientific explanation and displayed results**. It must:
1. **Import** from `src` (after the MPS-guard cell and the project-root setup), configure, call, display and explain.
2. Execute the whole project in the scientifically correct order, from Section 1 to the final submission audit (§7 section list).
3. Display tables, figures, diagnostics and evaluation results, and save them to `results/` and `figures/` through module functions.
4. Open every major section with WHAT/WHY/HOW (§0) and close it with a short interpretation of the displayed results.
5. Run gates through `utils.gate()`.
6. **Label every code cell's role** with a first-line tag and the same badge in the preceding markdown cell: `# [SETUP]`, `# [EXPLORATORY]`, `# [DATA PREPARATION]`, `# [QC GATE]`, `# [TRAINING]`, `# [VALIDATION]`, `# [INTERNAL TEST]`, `# [HIDDEN-TEST INFERENCE]`, `# [SUBMISSION]`, `# [PRESENTATION]`.
7. **No duplicated implementations.**
   - Notebook cells contain configuration, calls, short glue code and display code only.
   - Any function or class that is reused, longer than about 10 lines, or part of preprocessing, geometry, model, metrics or inference **must live in a module**.
   - Code shown for teaching purposes is displayed with `inspect.getsource(module.function)`, never re-typed.
8. Stay readable for examination: never a bare sequence of unexplained calls.

### 3.5 Import and execution reliability
- **Project root:**
  - the first cells locate the root with `utils`-independent code: walk upward from the notebook's directory (or `Path.cwd()`) until `CLAUDE.md` and `src/` are found;
  - insert the root at `sys.path[0]`;
  - assert `src.__file__` lies under that root;
  - all paths come from `config.load_config()`, resolved against the root.
  - The notebook therefore works whether Jupyter was started in the root or in `notebooks/`, and under papermill.
- **Stale imports:**
  - interactive development uses `%load_ext autoreload` and `%autoreload 2`;
  - every run records the SHA-256 of each `src/*.py` and `config/config.py` in its run-status file; a gate cell recomputes them and **fails if a module changed after it was imported**, telling the user to restart the kernel;
  - autoreload does not reliably update dataclass definitions or existing objects, so **gate-qualifying runs always use a fresh kernel via papermill**, never an interactive kernel.
- An editable install (`pip install -e .` with a `pyproject.toml`) is an allowed alternative only with approval and a decision-log entry. Do not maintain both mechanisms.

### 3.6 Source of truth and consistency
- **Modules** are the source of truth for reusable implementations. The **notebook** is the source of truth for workflow, order, explanations and displayed results.
- Never maintain competing implementations of preprocessing, geometry, model, metrics or inference. Training, validation and inference call **the same** `preprocess_ct()` and `restore_to_grid()`.
- `tests/` import the same module functions the notebook calls.

### 3.7 Standalone export (only if a single self-contained notebook is required for submission)
The original request was "one notebook where I run the final code", and the assignment might be read as asking for a self-contained file. **Ask the student and the instructor (Q7) before building this.** If it is required:
- `tools/export_standalone_notebook.py` generates `results/standalone/LCTSC_3D_UNet_Lung_Segmentation_standalone.ipynb` automatically:
  1. its first cells contain the **exact text** of `config/config.py` and every `src/*.py`, as `%%writefile` cells that recreate the package next to the notebook;
  2. then follow the central notebook's cells, unchanged.
- The exporter records the SHA-256 of every embedded file. A test verifies that the embedded text equals the current modules, so the copy cannot drift.
- The standalone notebook is **regenerated, never hand-edited**. It is validated with a smoke run, whose gate results must match the central notebook's smoke run.

### 3.8 Notebook editing and execution
- **Pairing:** run once `jupytext --set-formats ipynb,py:percent notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb`. Edit the `.py` pair, then run `jupytext --sync notebooks/LCTSC_3D_UNet_Lung_Segmentation.py`. Never hand-edit `.ipynb` JSON.
- **Execution:** `PYTORCH_ENABLE_MPS_FALLBACK=0 papermill notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb work/logs/runs/<run_id>.ipynb -p MODE <mode> -p PHASE_LIMIT <n> -p RUN_ID <run_id>`, from the project root.
- **Tests:** `PYTORCH_ENABLE_MPS_FALLBACK=0 pytest -q tests/` (or the relevant test files) from the project root.

### 3.9 Testing requirements
Tests use **synthetic data** or permitted LCTSC training/validation data. **Never** use hidden-test labels (none exist) or internal-test patients before G7. Data-dependent tests skip cleanly (with a reason) when data is absent, and are never reported as passed.

| File | Must verify |
|---|---|
| `test_geometry.py` | index→LPS→index round trip (random voxels, oblique and non-axial orientations, anisotropic spacing); slice normal and $t_k$ sorting with shuffled files; permutation/flip with affine update; voxel volume = \|det\| |
| `test_rtstruct.py` | ROI matching rule incl. aliases and ambiguity errors; synthetic RTSTRUCT on a synthetic CT: contour placement at the known voxels, nested contour → hole (even–odd), multiple contours per slice, unsupported types reported, out-of-FOV clipping reported, non-empty masks |
| `test_preprocessing.py` | HU calibration applied exactly once; clip/window/normalise values; body crop never cuts the synthetic lung; asymmetric-phantom forward/inverse identity; `restore_to_grid` exact shape and explicit background; training-path vs inference-path identity |
| `test_model.py` | input/output shapes for several patch sizes; forward and backward on CPU (and on MPS if available); random initialisation (no state-dict loading of foreign weights); parameter count matches the reported value |
| `test_metrics.py` | assignment worked example (mean 0.5 vs pooled ≈ 0.952); empty rules; undefined → NaN + reason; spheres/shifted-cube known HD95 and ASSD with anisotropic spacing; half-overlap Dice |
| `test_dataset.py` | split: no overlap, all sites in each partition, determinism by seed; internal-test guard raises before freezing; access-log entries |
| `test_submission.py` | validator detects wrong shape, dtype, non-binary values, NaN, extra axes, missing files and a modified `ct.npy`; export refuses without the frozen recipe or approval row; staged predictions never written into hidden-test folders by default |

Run the relevant tests before every gate (§6.1). Their results (counts passed/failed/skipped) appear in the gate CSV.

---

## 4. Verified facts (from a prior audit — re-verify in code; report any contradiction)

### 4.1 Training data — LCTSC (DOI 10.7937/K9/TCIA.2017.3R3FVZ08)
- **Patients:** 60 from 3 institutions (S1, S2, S3; 20 each).
  - `LCTSC-Train-S{1,2,3}-001…012` (36 patients);
  - `LCTSC-Test-S{1,2,3}-101…104, 201…204` (24 patients).
- **Metadata:** one study per patient; exactly 1 CT + 1 RTSTRUCT series each; no duplicated series UIDs; all transfers "success"; total size 5.15 GB.
- **RTSTRUCT source:** MIM ".simplified" for 59 patients. `LCTSC-Test-S1-101` is **Plastimatch-generated with no description**, and its CT row lacks `SeriesNumber`. Inspect it first.
- **ROIs:** `Lung_L`, `Lung_R`, heart, oesophagus, spinal cord. Target = `Lung_L ∪ Lung_R`.
- **Missing metadata fields (rows):** PatientAge 80/120; Manufacturer 21; SeriesDate 22; SeriesDescription 23.
- **Course helper repo** (`AI-For-Experimental-And-Applied-Physics/LCTSCProject2024`):
  - `load_ct_series` returns `transpose(1,2,0)` → **(row, col, slice)**;
  - `pixel_dim = sitk.GetSpacing()` = **(x, y, z)**; its "(z,y,x)" comment is wrong;
  - it casts to int16 *before* rescaling — do HU in float32;
  - `rt_utils` masks are (row, col, slice) with their own slice sorting, which must be **proven** equal to the CT sorting.
- The Lab 8/9/11 NIfTI copies (64³, 5 mm) are **the same 60 patients**. They are never extra data, and their 5 mm spacing must not be copied.

### 4.2 Hidden test (inspected)
- **Patients:** `LUNG1-001…010`. These are **NSCLC-Radiomics IDs, not LCTSC**: different institution and scanners, NSCLC patients with large tumours or atelectasis, and possibly a different contour convention. This is a **domain shift**.
- **`ct.npy`:** float64, Fortran order, shape **(512, 512, Z)** with Z ∈ [88, 134]. Integer-valued, finite.
- **HU range:** every case has min **−1024** and max **exactly +1000**, so the data is clipped to [−1024, 1000].
- **`pixdim.npy`:** ≈ (0.977, 0.977, 3.0) mm. Axis order assumed to match the array **(verify at G3)**.
- **Axis convention:** `imshow(ct[:,:,k])` shows the axial slice **rotated 90° (spine on the left)**. So the layout is NIfTI-like, not the course's (row, col, slice). Flips are undetermined.
- **`LUNG1-007` has `pixdim.npy` but no `ct.npy`.** Report it in every inventory and in the audit. Never fabricate a mask for it.
- `ct.npy` files are **read-only**. Record their SHA-256 at the first inventory and verify again before and after any mask write.

### 4.3 Course conventions (cite in markdown)
- **L01:** slices are ordered by $t_k=\mathbf n\cdot\mathbf p_k$ with $\mathbf n=\mathbf u\times\mathbf v$. Check $\delta_k$. HU = slope·SV + intercept, applied per slice. Build the index↔LPS affine and demonstrate the round trip. Report metadata missingness with its denominators.
- **L08:** metadata → pair → reconstruct → extract → export, then overlay QC. Windowing ≠ normalisation.
- **L09:** small dataset; physically plausible augmentation, synchronised on image and mask; CT interpolated linearly, mask kept categorical.
- **L10:** window about [−1000, 300] HU (training notebook) or [−1000, 400] (viewer). Body-mask recipe (soft-tissue seed [−100, 100] HU → closing → fill holes → largest component) is for cleanup only. Memory scales with X·Y·Z. Generators.
- **L11:** residual 3D U-Net blocks, sigmoid output, soft Dice with ε, Adam, ReduceLROnPlateau, failure-mode list, nnU-Net as a conceptual baseline only.

### 4.4 Open questions → `results/presentation/email_to_instructor_DRAFT.md`; defaults apply until answered
| # | Question | Default |
|---|---|---|
| Q1 | May the 24 `LCTSC-Test-*` cases be used for training? (The hidden test is LUNG1, but the brief says "use the challenge's designated training cases.") | **No:** they form the internal test, evaluated once after freezing |
| Q2 | Is `ct.npy` exactly the NIfTI release's voxel array? Which orientation codes? Is `pixdim` in array-axis order? | Establish via G3; NIfTI preferred |
| Q3 | Is the missing `LUNG1-007/ct.npy` intentional? | Report it as missing |
| Q4 | Was the [−1024, 1000] HU clipping intentional? | Apply the same clip to training inputs |
| Q5 | Does the hidden reference follow the LCTSC lung convention (tumour, trachea, main bronchi)? | Follow LCTSC; discuss as a limitation |
| Q6 | Do the lab NIfTI copies share the hidden-test orientation? | Don't rely on them; rebuild from DICOM |
| Q7 | Must the submitted code be one self-contained notebook, or is a notebook plus a Python package acceptable? | Package + central notebook; standalone export (§3.7) only if requested |

---

## 5. Non-negotiable rules (from the assignment)

1. **Random initialisation only.** No pretrained weights or encoders, no weight downloads.
2. **No external training data.** LCTSC only.
3. **Patient-level independence.** Split by patient *before* any slicing, patching or augmentation. Assert there is no overlap.
4. **Input-only preprocessing.** Every crop, resample and reorientation rule uses only the CT, so it runs on unlabeled CT.
5. **Identical intensity preprocessing** in training, validation and inference: one module function (`preprocessing.preprocess_ct`), called everywhere.
6. **Selection on validation only.** Checkpoint, preprocessing, threshold, post-processing, augmentation and spacing are selected **on the 9 validation patients only**, then frozen in `work/frozen_recipe.json` **before** the internal test and **before** hidden-test inference. Hidden-test outputs never inform any decision.
7. **Output contract:**
   - `uint8`, values ⊆ {0,1}, finite;
   - `ndim == 3`; no batch or channel axis;
   - **shape, axis order, slice order and voxel correspondence identical to the delivered `ct.npy`**;
   - file `lung_mask.npy` in the same folder;
   - folder names preserved; `ct.npy` unchanged (SHA-256).
8. **Primary metric:** 3D Dice once per patient on the full delivered-grid volume, then the arithmetic mean over patients.
   - No smoothing term.
   - Empty vs non-empty = 0; empty vs empty = 1.
   - Never average slice Dice or pool voxels across patients.
9. **Physically plausible augmentation.** No left–right mirroring (it creates situs-inversus anatomy); no HU remapping that destroys calibration.
10. **Hidden-test folders:** never modify, move or delete anything in `data/hidden_test_dataset/`. The only permitted write is `lung_mask.npy`, by `inference.export_masks()`, after approval. Never delete any data.

---

## 6. Execution model: modes, gates, status reporting, git

### 6.1 Gate semantics
`utils.gate()` writes `results/gates/gate_<Gx>_<scope>.csv` with the columns `check, critical, status, measured_value, criterion, detail`, plus a header block recording the run ID, git commit, module hashes and test summary.

- **`status`** ∈ {`PASS`, `FAIL`, `WARN`, `SKIPPED`, `NOT_RUN`}.
- **Scope** ∈ {`smoke`, `full`}.
- A **critical `FAIL` raises** and stops the run.
- A **`SKIPPED` or `NOT_RUN` check is never reported or counted as `PASS`.**
- **A gate counts as passed only with scope `full`**, all critical checks `PASS`, the **relevant pytest files passing**, and a fresh-kernel papermill run (§3.5). Smoke-scope results never satisfy a gate.
- Gates marked 👤 also need **explicit user confirmation**, recorded as a decision-log row (`status = frozen`, evidence = the user's reply).
- Thresholds labelled *(target)* or *(provisional)* are hardware- or data-dependent:
  - missing one triggers `WARN` plus a mandatory investigation recorded in the decision log;
  - **never** alter data, results or thresholds to make a check pass.

Relevant tests per gate:

| Gate | Tests |
|---|---|
| G0 | `test_geometry`, `test_rtstruct` (synthetic parts) |
| G1 | `test_geometry` |
| G2 | `test_rtstruct` |
| G3 | `test_geometry` |
| G4 | `test_preprocessing` |
| G5 | `test_dataset` |
| G6 | `test_model`, `test_metrics` |
| G7 | full suite |
| G8 | `test_submission` + full suite |

### 6.2 Modes
`MODE` ∈ {`"smoke"`, `"full"`}. `PHASE_LIMIT` ∈ {1…7} is the highest phase implemented so far.

**Smoke mode (phase-aware):**
- Executes only the sections of phases ≤ `PHASE_LIMIT`. Every later section is `SKIPPED` and reported as such.
- Never bypasses prerequisites. A section whose prerequisite gate has not passed in `full` scope is **skipped**, with the reason. In particular:
  - no hidden-test inference of any kind before G3 has passed (full);
  - **no write to real hidden-test folders, ever**. Smoke outputs go **only** to `work/smoke_masks/`, are labelled "pipeline test — not predictions", are deleted at the start of each smoke run, and **must not inform any decision**;
  - no final hidden-test predictions before `frozen_recipe.json` exists (G7).
- **Subset:** a fixed list of 5 `LCTSC-Train-*` patients (2 from S1, 2 from S2, 1 from S3), set in `config.py`. After G5, only patients from the **training partition** are used. **Never** use internal-test patients.
- **Tiny settings:** 2 epochs × 5 iterations, the smallest benchmarked patch, inference on at most 2 hidden-test cases (only if G3 passed).
- The same module functions and checks run as in full mode, with scope `smoke`. Checks that need the full cohort are `SKIPPED (smoke)`.
- **Runtime target: < 15 min on the M4.** If it is exceeded, shrink the subset or iterations, never the checks. Report the actual time.
- **Every run** writes `results/run_status/<run_id>.csv`: section, phase, role tag, status (`EXECUTED` / `SKIPPED` + reason / `FAILED` + error), duration, plus the module hashes.

**Full mode:** everything up to `PHASE_LIMIT`, on the full cohort. Data-preparation gates G0–G5 run on all 60 patients.

### 6.3 Decision log — `results/decision_log.csv` (via `utils.log_decision()`)
- **Columns:** `decision_id, date, phase, question, alternatives_considered, evidence, selected_decision, scientific_justification, status` (`provisional` | `frozen` | `superseded`), `superseded_by`.
- **Append-only.** A new decision supersedes an old one by marking the old row `superseded`; never delete or edit history.
- **Mandatory entries include:** canonical orientation; ROI matching rule; rasterisation rule; HU clipping; window; target spacing; crop margin; split; operator replacements; architecture and patch; batch size; worker count; loss weights; optimiser and schedule; augmentation set; checkpoint; threshold; post-processing; structure adaptations; standalone-export decision; every user approval at a ⛔ checkpoint.

### 6.4 Git (local only, never push)
- `.gitignore` excludes `data/`, `work/`, `results/predictions/`, `results/standalone/`, `*.pt`, `*.npy`, `*.npz`, `*.nii*`, `*.dcm`, `.venv/`.
- **Never commit** patient data, hidden-test predictions or checkpoints.
- Before each gate commit:
  1. `git status`;
  2. confirm the exclusions (`git check-ignore`);
  3. run the relevant pytest files and a smoke run;
  4. `jupytext --sync`;
  5. commit **only after the gate passed**, with message `gate <Gx> passed (full): <summary>`.
- Never amend, rebase or rewrite earlier commits to hide a failure. Record failed attempts in the decision log.

---

## 7. Phases, notebook sections and quality gates

**Notebook sections and the modules that implement them:**

| § | Section | Role tag | Main modules |
|---|---|---|---|
| 1 | Overview | SETUP | — |
| 2 | Imports, config, environment, MPS smoke test | SETUP | config, utils |
| 3 | Dataset discovery & metadata | EXPLORATORY / QC GATE | data_analysis, dicom_reader, rtstruct_reader |
| 4 | CT DICOM reconstruction | DATA PREPARATION | dicom_reader, geometry |
| 5 | RTSTRUCT interpretation & rasterisation | DATA PREPARATION | rtstruct_reader, geometry |
| 6 | Image–mask geometry verification | QC GATE | geometry, visualization |
| 7 | EDA & visual QC | EXPLORATORY | data_analysis, visualization |
| 8 | CT preprocessing & normalisation | DATA PREPARATION | preprocessing |
| 9 | Patient-level split | DATA PREPARATION | dataset |
| 10 | Dataset & loader | DATA PREPARATION | dataset |
| 11 | Augmentation | DATA PREPARATION | augmentation, visualization |
| 12 | 3D U-Net | SETUP | model |
| 13 | Initialisation, shapes, MPS benchmark, overfit test | QC GATE / TRAINING | model, training |
| 14 | Losses & metrics | SETUP | losses, metrics |
| 15 | Training config | TRAINING | config, training |
| 16 | Training | TRAINING | training |
| 17 | Learning curves | VALIDATION | visualization |
| 18 | Patient-level validation | VALIDATION | evaluation, metrics |
| 19 | Qualitative analysis | VALIDATION | visualization |
| 20 | Controlled improvements | VALIDATION | training, evaluation |
| 21 | Final selection & freezing → internal test | VALIDATION / INTERNAL TEST | evaluation, inference |
| 22 | Hidden-test inspection | HIDDEN-TEST INFERENCE | data_analysis, visualization |
| 23 | Full-volume inference | HIDDEN-TEST INFERENCE | inference, evaluation |
| 24 | Restoration to delivered grid | HIDDEN-TEST INFERENCE | preprocessing |
| 25 | Mask export | SUBMISSION | inference |
| 26 | Submission validation | SUBMISSION | inference |
| 27 | Results & limitations | PRESENTATION | evaluation, visualization |
| 28 | Conclusions & future work | PRESENTATION | — |

**Phase overview:**

| Phase | Sections | Prerequisites | Outputs | Gate(s) |
|---|---|---|---|---|
| 0 Inspection | — | none | Inspection report (§9) | user approval |
| 1 Discovery | 1–3 | Phase 0 approval; package skeleton for implemented modules + tests; DICOM downloaded (approval) | metadata/CT/RT audits, hidden inventory + hashes | G0 👤 |
| 2 Reconstruction | 4–5 | G0 | `data/processed/cases/*.npz`, affines | G1, G2 |
| 3 Geometry QC | 6–7 | G1, G2 | QC gallery, orientation report | G2 👤, G3 👤 |
| 4 Preprocessing, split | 8–11 | G3 | `preprocess_ct`, `GridMapping`, `work/cache/`, `results/tables/split.json`, loader, augmentation gallery | G4, G5 👤 |
| 5 Model | 12–14 | G5 | model, benchmark CSV, overfit report, metrics with tests | G6 👤 |
| 6 Training & selection | 15–21 | G6 + approved time budget | checkpoints, validation tables, ablations, frozen recipe, internal-test results | G7 👤 |
| 7 Inference & submission | 22–28 | G7 | staged predictions → approval → masks, audit, presentation package | G8 👤 |

### Phase 1 — Discovery (§1–3) → G0
Migrate the existing Phase 1 notebook into modules (§3.1). Verify it against this spec.

**G0 criteria:**
- metadata: 60 patients, each with exactly 1 CT + 1 RTSTRUCT in 1 study (critical);
- no duplicated series (critical);
- DICOM present for all 120 series (critical);
- every RTSTRUCT references its CT series and frame of reference (critical);
- lung contours lie on CT slice planes within 0.10 mm (critical, provisional tolerance);
- usable-patient count with every exclusion explained (`WARN` if < 60; any exclusion needs 👤 approval);
- hidden inventory complete, with missing files listed (`WARN`, never `PASS`, while `LUNG1-007` lacks a CT);
- no hidden ID overlaps LCTSC (critical);
- SHA-256 recorded for every `ct.npy` (`results/tables/hidden_test_inventory.csv`).

### Phase 2 — Reconstruction and rasterisation (§4–5) → G1, G2

**CT** (`dicom_reader`):
- Read with SimpleITK or pydicom, using your own sorting by $t_k$.
- Check series and frame-of-reference membership.
- Apply HU in float32 **exactly once**. Detect library rescaling by recomputing one slice from raw pydicom values; require max |Δ| ≤ 0.5 HU.
- Store `image_hu`, `spacing` (array-axis order), `origin`, `direction`, and the 4×4 **index→LPS affine** (`geometry`).

**RTSTRUCT — inspect before rasterising** (`rtstruct_reader`) and report, per patient:
- ROI definitions (number ↔ name), matching rule and aliases;
- `ContourGeometricType` counts;
- referenced series UID; referenced `SOPInstanceUID`s (all present in the CT?); `FrameOfReferenceUID` match.

**Rasterisation rule** (decision log):
- Transform vertices (mm, LPS) through the **inverse affine** to fractional indices. Never treat coordinates as indices.
- Fill per slice with `skimage.draw.polygon`, voxel-centre convention documented.
- Several contours of one ROI on one slice are combined with the **even–odd (XOR) rule**. This represents **nested contours and holes**. Detect and report *overlapping non-nested* contours.
- Only `CLOSED_PLANAR` contours are rasterised. Other types are reported and excluded, with a justification.
- Vertices outside the CT field of view are clipped to the grid. Report the fraction and area affected (`WARN` plus investigation if non-zero).
- Acknowledge the partial-volume ambiguity at the boundary (±0.5 voxel).

**Comparison with `rt_utils`** on ≥ 5 patients (≥ 1 per site, plus `LCTSC-Test-S1-101`):
- report Dice and any slice-order flip;
- **agreement does not prove correctness**; correctness comes from the G2 physical checks and overlays.

**Canonical convention:** one array convention, chosen so that **LCTSC arrays are in the same anatomical layout as the hidden-test `ct.npy`** once G3 has established it.
- Use explicit permutations and flips with the affine updated (`geometry`), recorded as `axis_codes`.
- Hidden-test arrays are **never re-indexed in the stored output**; any internal permutation is exactly inverted.

**Cache:** `data/processed/cases/<PatientID>.npz` with `image_hu` (int16), `lung_left`, `lung_right`, `lung` (uint8), `spacing`, `affine`, `axis_codes`.

**G1 (CT), per patient:**
- regular stack (max $|\delta_k-\text{median}|$ ≤ 0.01 mm, provisional) — critical;
- one orientation and frame of reference — critical;
- HU applied once (≤ 0.5 HU) — critical;
- affine round trip on 1000 random voxels, error < 1e-6 voxel — critical;
- outside-FOV padding → −1024 and air median ≈ −1000 ± 50 HU — `WARN`.

**G2 (masks), per patient:**
- exactly one `Lung_L` and one `Lung_R` ROI, both non-empty — critical;
- **contour-vertex → mask-boundary distance**: median ≤ 0.5 voxel *(target)* and 95th percentile ≤ 1.0 voxel *(target)*; median > 1 voxel is critical;
- **left/right check via the affine**: the `Lung_L` centroid has larger LPS-x than the `Lung_R` centroid — critical;
- mean lung HU in [−900, −650] *(provisional)* — `WARN`; report the fraction of voxels > −300 HU;
- **lung volume** = count × |det(affine[:3,:3])| mm³ → litres. Outside ≈ 1.5–8 L *(provisional)* → `WARN` plus an anatomical investigation. **Never an exclusion rule.**
- 26-connected component counts reported.
- 👤 the user reviews the QC gallery (Phase 3) before G2 is final.

### Phase 3 — Geometry verification and QC (§6–7) → G2 👤, G3 👤

**QC gallery for every patient** (`visualization`, saved to `figures/qc/`):
- axial, coronal and sagittal views at superior, middle and inferior lung levels;
- spacing-correct aspect; window [−1000, 400] HU;
- `Lung_L`, `Lung_R` and the union in distinct colours;
- orientation letters R/L/A/P/S/I.

**Extras:**
- HU histograms per site; the same slice under two windows; 3D marching-cubes renders for 3 patients.
- **Demonstrate why equal shapes are insufficient:** a deliberately flipped mask with an identical shape, and its Dice against the truth.

**G3 — hidden-test orientation and correspondence:**
1. **Primary evidence (if `data/hidden_test_nifti/` exists):**
   - load with nibabel;
   - compare its voxels with `ct.npy` (`np.array_equal`, or max |Δ| ≤ 0.5 HU) after an explicitly stated permutation and flips;
   - read `nibabel.orientations.aff2axcodes`;
   - compare `header.get_zooms()` with `pixdim.npy` element by element (**this verifies the pixdim axis order**).
2. **Independent anatomical verification** (always):
   - vertebral body posterior; heart predominantly left; liver dome under the right hemidiaphragm; apices superior; table posterior;
   - shown for a training case and **every** hidden-test case, side by side in canonical orientation, annotated;
   - plus a consistency check: the ≈ 3.0 mm axis is the one with Z ∈ [88, 134] elements, and extents are plausible.
3. **Report** in `results/orientation_decision.md`: original and canonical axis codes; permutation and flips for LCTSC; the updated affine; the pixdim verdict; the evidence.
4. **Verdict:**
   - `VERIFIED` — NIfTI evidence and landmarks agree.
   - `PROVISIONAL` — landmarks only. **Anatomical plausibility is not proof of exact voxel correspondence.**
   - `AMBIGUOUS`.
   - Always **stop and ask the user**: `PROVISIONAL` needs explicit approval, recorded in the decision log; `AMBIGUOUS` blocks Phase 4.

### Phase 4 — Preprocessing, split, loader, augmentation (§8–11) → G4, G5 👤

**`preprocessing.preprocess_ct(ct_hu, spacing, cfg) -> (x, GridMapping)`** — input-only, one function used everywhere:
1. Clip HU to [−1024, 1000] (Q4 default).
2. Body mask (L10 recipe) → bounding box + 10 mm margin *(provisional)* → crop.
3. Resample to `target_spacing` = **(2.0, 2.0, 3.0) mm (provisional default)**, finalised from the G4 ceiling and the G6 benchmark; 1.5 mm in-plane is an ablation candidate. Linear interpolation for CT.
4. Window to **[−1000, 400] HU (provisional)**; [−1000, 300] is the validation alternative.
5. Rescale to [0, 1].
6. Pad to a multiple of 2^(number of downsamplings).

**`geometry.GridMapping`** (JSON-serialisable): original shape, spacing, permutation and flips, crop bbox, zoom factors, resampled shape, padding.

**`preprocessing.restore_to_grid(score, mapping) -> score_on_original`:**
- unpad;
- inverse-resample **soft scores** linearly via `scipy.ndimage.map_coordinates`, with coordinates built from the mapping and an explicit `output_shape` (never `zoom` rounding);
- paste into the crop with an **explicit 0 outside**;
- undo the permutation and flips;
- threshold only afterwards.
- Categorical masks are restored with nearest neighbour.

**G4:**
- **Round trip** for **all 36 development patients**, per patient, with mean, min and max.
  - Target ≥ 0.99 *(target)*.
  - Missing it → `WARN` plus an investigation of interpolation, affine, axis transforms, crop restoration and target spacing (decision log).
  - The **measured** value is reported as the **preprocessing resolution ceiling** (presentation figure).
  - **Critical:** a centroid shift > 1 target voxel in any patient means a mapping bug.
- Three-plane overlays of original vs round-trip masks for the worst 3 patients.
- **Asymmetric phantom** forward/inverse with nearest interpolation: exact equality — critical (`test_preprocessing`).
- Body crop **never cuts annotated lung** in any of the 60 patients — critical.
- Training-path vs inference-path preprocessing identical (max |Δ| = 0) — critical.

**Split** (`dataset`; `results/tables/split.json`, seed logged):
- 36 `LCTSC-Train-*` patients → **27 train / 9 validation**, with **3 validation patients per site**;
- internal test = the 24 `LCTSC-Test-*` patients, **untouched until G7**;
- 5-fold CV is optional, only if the G6 timing and the approved budget allow it (decision log).

**Internal-test guard** (`dataset`): raises an error if an internal-test ID is requested before `work/frozen_recipe.json` exists, and logs every access to `results/tables/internal_test_access_log.csv`.

**G5:**
- zero overlap — critical;
- all 3 sites in each partition — critical;
- split saved and `test_dataset` passing — critical;
- 👤 the user approves the split.

**Loader** (`dataset`):
- training patches at the **benchmarked** size, foreground-centred with probability 0.5 *(provisional)*, otherwise random within the body;
- full-volume Gaussian-weighted sliding window (overlap 0.5) for validation;
- RAM cache from `work/cache/`, size reported.

**Augmentation** (`augmentation`; synchronised; linear for CT, nearest for the mask; probability ≈ 0.3 each; all provisional, finalised by ablation):
- rotation ±10° cranio-caudal, ±5° about the others;
- isotropic scaling 0.9–1.1; translation;
- Gaussian noise (σ stated in HU and normalised units); mild blur;
- contrast ±10 %, offset ±20 HU.

Show a gallery of augmented pairs, discuss field-of-view and padding effects, and justify the physical plausibility of each transform.

### Phase 5 — Model, benchmark, overfit test, metrics (§12–14) → G6 👤

**Architecture** (`model`, benchmark-dependent):
- Start with a **conservative 4-level residual 3D U-Net** (Çiçek 2016; residual blocks as in L11):
  - base 16 channels, doubling, cap 256;
  - block = 2 × [Conv3d 3³ → InstanceNorm3d(affine) → LeakyReLU(0.01)] + 1×1×1 projection shortcut;
  - stride-2 conv downsampling (anisotropic (2,2,1) at the first level if spacing justifies it);
  - upsampling by whichever of ConvTranspose3d or trilinear+conv passed the smoke test;
  - skip connections by concatenation;
  - 1×1×1 conv → 1 logit;
  - Kaiming init; random initialisation only.
- InstanceNorm is chosen because batches are tiny; explain why BatchNorm statistics would be unreliable.
- **Report:** trainable parameter count; feature-map shapes per level; receptive field **in voxels and in mm**; forward and backward time; peak MPS memory.
- Channels or depth increase **only after** a successful benchmark.

**Mandatory MPS benchmark** (`model.benchmark_mps`) → `results/tables/mps_benchmark.csv`:
- **Grid:** batch starting at **1**, then 2; patch sizes increasing (e.g. 64×64×32 → 96×96×48 → 128×128×64 → larger if feasible); base channels 16 first, then 24/32 only if feasible.
- **Per configuration:**
  - 3 warm-up iterations, then ≥ 20 timed iterations of forward + backward + optimiser step, with `torch.mps.synchronize()` before each timestamp;
  - sample `torch.mps.current_allocated_memory()` and `torch.mps.driver_allocated_memory()` (where supported) **after the forward pass, after the backward pass and after the optimiser step**; the peak is the maximum of these samples;
  - catch out-of-memory errors, record them, and call `torch.mps.empty_cache()`.
- **Also benchmark** sliding-window inference on a synthetic array of the largest hidden-test shape.
- **CSV columns:** `config_id, batch, patch, base_channels, levels, params, t_iter_median_s, t_iter_iqr_s, cur_alloc_fwd/bwd/opt_GB, driver_alloc_fwd/bwd/opt_GB, peak_GB, status`.
- **Selection rule** (decision log):
  - peak driver memory ≤ budget **minus ≥ 20 % headroom** *(provisional)*;
  - schedule fits the approved time budget;
  - prefer the largest physical field of view, then batch 2 over batch 1.
- **128×128×64 at batch 2 is a starting target, not a guaranteed setting.**

**Mandatory overfit experiment** (`training`):
- one training patient; augmentation off; a fixed set of patches;
- a few hundred iterations, tracking training loss and that patient's **full-volume Dice**;
- prediction overlays;
- target Dice > 0.95 *(diagnostic target)*.
- If missed: investigate geometry, labels, loss, sampling, capacity and optimisation before continuing.
- Explain that **fitting one patient proves learnability, not generalisation**.

**Losses** (`losses`):
- $\mathcal L = \alpha\,(1-\text{SoftDice}_\varepsilon) + \beta\,\text{BCEWithLogits}$, with α = β = 0.5 *(provisional)* and ε = 1e-5, batch-level soft Dice.
- Explain each term, and how the loss differs from the evaluation Dice (no ε, binarised, per patient).

**Metrics** (`metrics`, pure NumPy/SciPy, `test_metrics`):
- **Dice** per the assignment, with the empty rules.
- **Sensitivity** TP/(TP+FN): undefined if G is empty. **Precision** TP/(TP+FP): undefined if P is empty.
- **Volumetric similarity** VS = 1 − |FN−FP|/(2TP+FP+FN): undefined if both are empty.
- **Surfaces:**
  - surface = mask ∧ ¬erosion(mask, 6-connected structuring element);
  - distances via `distance_transform_edt(~surface_other, sampling=spacing)`, **spacing in array-axis order** (asserted against the affine).
- **HD95 convention:** max(P95 d(∂P→∂G), P95 d(∂G→∂P)), in mm, stated in markdown (other conventions exist).
- **ASSD:** (Σ d(∂P→∂G) + Σ d(∂G→∂P)) / (|∂P| + |∂G|), in mm.
- **Undefined values** → `NaN` with a reason flag, **never arbitrary numbers**. Summaries report the undefined counts.
- Justified with Taha & Hanbury 2015. **The primary score remains the mean patient-level Dice.**

**G6:**
- every required operator `OK` on MPS or replaced — critical;
- benchmark CSV present; selected configuration within budget with headroom — critical;
- `test_model` and `test_metrics` pass — critical;
- overfit experiment reported (target missed → `WARN`, and continuing needs 👤 approval with documented reasons);
- **training-time estimate presented and the student's maximum time budget obtained** — critical, 👤.

### Phase 6 — Training, validation, selection, freezing (§15–21) → G7 👤

**Time budget:** ask the student for the maximum training time. Estimate (`training.estimate_time`)
$T = N_\text{iter}\cdot t_\text{iter} + N_\text{val}\cdot t_\text{val} + N_\text{ckpt}\cdot t_\text{ckpt}$,
using the measured median iteration time (≥ 20 iterations including the optimiser step), the measured validation time and the checkpoint overhead. Derive the number of epochs from the budget. Present the estimate and the exact command, then **wait for approval**:

`PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i nohup papermill notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb work/logs/runs/full_<id>.ipynb -p MODE full -p PHASE_LIMIT 6 -p RUN_ID full_<id> > work/logs/runs/full_<id>.log 2>&1 &`

**Training** (`training`):
- AdamW, lr 1e-3 with linear warm-up then cosine/poly decay; weight decay 1e-5 (all provisional);
- gradient clipping;
- float32 by default. `autocast` is allowed only if the smoke test passed **and** a controlled comparison shows no loss of validation Dice (decision log);
- fixed iterations per epoch; a checkpoint every epoch (`work/checkpoints/`); resume support.
- **Log** (`work/logs/<run_id>_epochs.csv`): train loss, validation loss, validation Dice (mean/median/min), lr, seconds, memory.

**Validation** (`evaluation`):
- every k epochs, full-volume sliding-window inference on the **9 validation patients**;
- restore to the original LCTSC grid; hard Dice per patient;
- **checkpoint selection by mean validation Dice only.**

**§17 Learning curves:** interpret over- or underfitting explicitly.

**§18 Validation report:**
- `results/tables/validation_per_patient.csv` with Dice, sensitivity, precision, VS, HD95, ASSD;
- mean ± SD, median, IQR, min/max; per-site breakdown;
- **95 % bootstrap CI over patients** (10 000 resamples), with the caveat that n = 9;
- strip/box plot.

**§19 Qualitative:**
- best, median and worst cases: overlays plus FP/FN error maps;
- failures classified with the L11 list: boundary leakage, collapsed or tumour lung, trachea/bronchi, apex/base, FOV truncation, fragmentation.

**§20 Controlled improvements:**
- same split and seed, **one factor at a time**, short schedule, labelled "indicative";
- candidates: window [−1000, 300] vs [−1000, 400]; augmentation on/off; spacing 2.0 vs 1.5 mm in-plane; post-processing (largest 2 components above 1 % of lung volume; optional hole filling) on/off; threshold sweep 0.3–0.7 (0.5 unless validation clearly supports another value);
- **candidates not executed are registered as "not run"** in `results/experiments.csv`.

**Calibration** (Guo et al. 2017, `metrics`):
- reliability diagram and ECE inside the body mask on validation patients;
- state that this applies a *classification* concept to segmentation, and that a sigmoid score is not automatically a probability.

**§21 Freeze:**
- write `work/frozen_recipe.json`: checkpoint SHA-256, effective config, threshold, post-processing, orientation verdict, git commit, module hashes; copy the checkpoint to `work/checkpoints/final.pt`;
- commit the code state;
- **then** evaluate the 24 internal-test patients **once** (`results/tables/internal_test_per_patient.csv`);
- no revision afterwards; disappointing results are reported honestly.

**G7:**
- recipe exists, and its commit precedes the internal-test evaluation — critical;
- access log shows **no internal-test access before freezing** and exactly one evaluation — critical;
- all selection decisions cite validation evidence only — critical;
- full test suite passes — critical;
- 👤 the user approves the frozen recipe.

### Phase 7 — Hidden-test inference and submission (§22–28) → G8 👤

- **§22:** re-inventory; verify SHA-256; display every case in canonical orientation.
- **§23–24:** `inference.predict_patient(folder, recipe) -> np.ndarray`:
  - `ct.npy` read-only;
  - frozen preprocessing with `pixdim`;
  - sliding window → soft score;
  - `restore_to_grid`;
  - frozen threshold and post-processing;
  - result is `uint8` with `shape == ct.shape`.
  - Staged to **`results/predictions/<patient>/lung_mask.npy`**.
- **Approval package (⛔), before §25:**
  - frozen checkpoint hash; frozen preprocessing config; threshold and post-processing;
  - orientation verdict and evidence;
  - input SHA-256 verification;
  - per patient: prediction shape, dtype and unique values; predicted volume (L, with `WARN`s); connected components;
  - three-plane overlays for **every** available patient;
  - the list of missing CTs (`LUNG1-007`).
- **§25:** only after explicit approval (decision-log row), `inference.export_masks()` copies the staged masks to `data/hidden_test_dataset/<patient>/lung_mask.npy`, then re-verifies the hashes.
- **§26 Validator** (`inference.validate_submission`) → `results/submission_audit.csv`, per folder:
  - exactly one `lung_mask.npy`; reload it;
  - shape equal to `ct.npy`; dtype `uint8`; values ⊆ {0,1}; finite; `ndim == 3`; non-empty;
  - `ct.npy` SHA-256 unchanged; folder name unchanged.
  - Missing CTs are listed explicitly.
- **§27–28:**
  - results summary: validation, internal test, and hidden-test *sanity statistics only* — **no hidden-test Dice**;
  - limitations: 27 training patients; one 9-patient validation split; domain shift; annotation convention; MPS non-determinism; calibration; no clinical validation;
  - one concrete improvement.

**G8:**
- validator `PASS` for every patient with a CT — critical;
- hashes unchanged — critical;
- `test_submission` and the full suite pass — critical;
- missing CTs reported (`WARN` while any remain);
- 👤 approval recorded.

### After G8 — presentation and final packaging
- **Figures:** pipeline (with a module map); cohort/spacing; alignment QC; preprocessing chain; G4 resolution ceiling; architecture; benchmark; augmentation; learning curves; per-patient Dice with CI; best and difficult cases; ablation table (with "not run" rows); calibration; hidden-test overlays.
- **`results/presentation/presentation_outline.md`:** problem & data → CT physics/HU → geometry & alignment → preprocessing → model → training/validation protocol → results → qualitative → augmentation rationale → limitations → improvement. About 11 slides, 10 minutes.
- **`results/presentation/exam_questions.md`:** ≥ 25 questions with answers citing **this project's measured numbers and figures**, including questions on the software design (module roles, how duplication is avoided, how the hidden test is protected).
- **README.md:** installation (venv, `requirements.txt`, MPS check); the module map and each module's role; how to run tests, a smoke run and the full run; where outputs go; the standalone-export procedure (if applicable).
- **Final demonstration** (required before done):
  1. a fresh-kernel papermill run of the central notebook in `full` mode from cached data, completing through §26 using the module implementations;
  2. `pytest -q tests/` all passing (skips reported);
  3. all gate CSVs at scope `full` intact;
  4. if a standalone export is required, its smoke run reproduces the central notebook's smoke gate results.

---

## 8. Approval checkpoints (⛔ — stop, present, wait for an explicit "yes")

1. **After Phase 0 inspection:** before modifying, moving or creating files, installing anything, downloading data or running anything long.
2. **Before installing packages or tools:** show the commands.
3. **Before the DICOM download** (5.15 GB).
4. **G0:** any patient exclusion; the migration of the existing notebook into modules.
5. **G2/G3:** QC gallery and orientation verdict.
6. **G5:** the split.
7. **G6:** architecture/patch selection; the student's time budget; the time estimate and command before the full run. Also needed if the overfit target is missed.
8. **G7:** the frozen recipe, before the internal-test evaluation.
9. **Hidden-test write:** the approval package, before `inference.export_masks()` runs.
10. **Ad hoc:** any critical failure with an unclear cause; any conflict with the assignment; any §4.4 question becoming decisive; any change to the project structure or the import mechanism; building the standalone export.

Each approval is recorded in the decision log.

---

## 9. How you start (Phase 0 — inspection only, no modifications)

1. Read `docs/assignment.txt` **completely**.
2. Read the relevant lab lectures (L01, L08, L09, L10, L11) and the two papers.
3. Inspect the repository: the existing notebook (list its sections, its inline helpers to migrate, and any gates with evidence of what has actually run), any jupytext pair, `src/`, `tests/`, `config/` if present, `data/metadata.csv`, `data/` subfolders, and the environment (read-only commands only).
4. Identify every **conflict** between the assignment and this specification (including Q7: one self-contained notebook vs package + notebook), and every contradiction with §4.
5. Report:
   - your task understanding (≤ 15 bullets);
   - the **five largest risks**;
   - the existing sections and gates, with evidence;
   - the proposed migration plan to the modular structure (which helper goes to which module);
   - missing dependencies (with proposed install commands);
   - a phase-by-phase todo list.
6. **Ask permission** before modifying files, installing packages, downloading data or executing long-running operations. Begin implementation only after approval.

### Working style throughout
- Work in small steps: module function → unit test → notebook call → smoke run → gate → commit.
- **Evidence over assertion.** Every claim ("aligned", "improved", "converged") points to a number, figure, test or check produced in this project. **Never invent data, measurements or results.** If something was not run, write "not run".
- **Fail loudly.** Never suppress errors, and never resize or flip until numbers look right. Investigate causes and explain them.
- Use type hints and docstrings (with shapes, dtypes, units, axis order), and give names meaning. Every number lives in `config.py` with its unit and rationale.
- **Figures:** a title, axis labels with units, a legend if needed, and a one-sentence interpretation in the next markdown cell. No decorative plots.

### Phase report (in chat, after every phase)
1. What was built: modules and functions (with paths), notebook sections, tests.
2. Run status: executed, skipped and failed sections (from `results/run_status`).
3. Test results (passed/failed/skipped per file).
4. Checks with **measured values** and statuses (gate CSV).
5. Figures to review (paths).
6. Decisions made (decision-log IDs) and why.
7. Open issues and risks.
8. **Teaching block:** the key scientific lessons of the phase, plus 3–5 questions the student should be able to answer orally.

---

## 10. Definition of done

- [ ] Phase 0 report delivered and approved.
- [ ] The modular package is implemented: no empty modules; no duplicated implementations in the notebook; no circular imports.
- [ ] The central notebook runs top to bottom in `full` mode in a fresh kernel from cached data, using the modules; the latest smoke run is fully `EXECUTED` up to `PHASE_LIMIT 7`.
- [ ] `pytest -q tests/` passes (skips reported with reasons).
- [ ] G0–G8 recorded with scope `full`; all critical checks `PASS`; every 👤 approval in the decision log.
- [ ] `results/tables/mps_benchmark.csv`, the overfit report and the time estimate are present; the selected configuration is justified by measurements.
- [ ] `work/frozen_recipe.json` committed **before** the internal-test evaluation and before any hidden-test inference (git history and access log agree).
- [ ] Validation and internal-test per-patient tables with mean ± SD, median, min/max, 95 % CI, HD95/ASSD (mm), and undefined counts.
- [ ] `lung_mask.npy` for every hidden-test patient with a CT, written after approval via `inference.export_masks()`; `results/submission_audit.csv` all `PASS`; missing CTs (`LUNG1-007`) listed; `ct.npy` hashes unchanged.
- [ ] `results/decision_log.csv` complete; `results/experiments.csv` includes the "not run" entries.
- [ ] README, `requirements.txt`, `requirements-lock.txt`, presentation outline, ≥ 25 exam Q&A and the instructor email **draft** are present.
- [ ] Standalone export built and validated **only if** required (Q7).
- [ ] `results/DELIVERABLES.md` lists every deliverable D1–D22 with its path.
