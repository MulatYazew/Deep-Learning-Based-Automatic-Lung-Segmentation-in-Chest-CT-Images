# Deep-learning-based automatic lung segmentation in chest CT (LCTSC → hidden NSCLC-Radiomics test)

University of Pavia — *Artificial Intelligence for Experimental and Applied Physics* (lab: I. Postuma).

We train a residual 3D U-Net **from random initialisation** on LCTSC to segment `Lung_L ∪ Lung_R`. It then writes a
binary `lung_mask.npy` for each hidden-test patient, on the exact delivered grid.

- The executable workflow is the central notebook `notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb`.
- Every implementation lives in the package `src/`; all parameters are in `config/config.py`.
- The assignment is `docs/assignment.txt`. How an AI assistant was used in this project is stated in `ai_disclosure/AI_USE_STATEMENT.md`.

> A good Dice on this dataset is **not** clinical validation.

## Installation (macOS, Apple Silicon, PyTorch + MPS)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt        # direct dependencies (version ranges)
# exact environment used for the results:
.venv/bin/pip install -r requirements-lock.txt
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -c "import torch; print(torch.backends.mps.is_available())"
```

No CUDA is used. `PYTORCH_ENABLE_MPS_FALLBACK=0` is enforced in four places: shell commands, `src/__init__.py`,
`tests/conftest.py` and the notebook's first cell. An unsupported operator therefore fails loudly instead of silently
running on the CPU.

## Data layout (never committed)

```text
dataset/lctsc/<PatientID>/<study>/<series>/*.dcm        LCTSC DICOM (60 patients, CT + RTSTRUCT)
dataset/metadata/metadata.csv                          TCIA manifest
dataset/hidden_test_nifti/LUNG1-xxx/CT.nii.gz          hidden test, NIfTI release (read-only)
dataset/hidden_test_dataset/LUNG1-xxx/{ct.npy,pixdim.npy}  hidden test, the assignment's .npy release (read-only)
dataset/processed/cases/<PatientID>.npz                reconstructed HU volume + masks + affine (Phase 2 output)
```

## Folders

| Folder | Purpose | In git? |
|---|---|---|
| `notebooks/` | The one notebook that runs the whole project and shows its results | yes |
| `src/` | All Python code, one module per responsibility (table below) | yes |
| `config/` | `config.py`: every parameter in one place, with unit and rationale | yes |
| `tests/` | Automated tests (pytest) of the same functions the notebook calls | yes |
| `docs/` | Course inputs: the assignment text and the lecture PDFs (read-only) | assignment only |
| `dataset/` | Patient data: raw LCTSC DICOM, metadata, both hidden-test releases, reconstructed cases | never |
| `work/` | Regenerable machine files: preprocessed cache, model checkpoints, frozen recipe, run logs | never |
| `results/` | Evidence and deliverables: gates, decision log, tables, run status, presentation, submission copy | yes (except masks) |
| `figures/` | All figures (PNG, 200 dpi), grouped by topic | yes |
| `ai_disclosure/` | How an AI assistant was used, and the specification it followed | yes |
| `.venv/` | The project's private Python environment | never |

`__pycache__/` folders are created automatically by Python (compiled bytecode) and are ignored by git.

## Project flow

The notebook runs eight stages in order. Each stage ends with a quality gate: a table of measured checks in
`results/gates/`. A failed critical check stops the run, and later stages never start without the earlier gates.

```text
 STAGE                         NOTEBOOK §  MODULES                                   KEY OUTPUT                        GATE
 1 Discover data               1–3         data_analysis, dicom_reader, rtstruct_reader  audits, hidden inventory + hashes  G0
 2 Reconstruct CT + masks      4–5         dicom_reader, rtstruct_reader, geometry   dataset/processed/cases/*.npz     G1, G2
 3 Verify geometry             6–7         geometry, data_analysis, visualization    orientation report, QC figures    G3
 4 Preprocess + split          8–11        preprocessing, dataset, augmentation      work/cache/, split.json           G4, G5
 5 Model check                 12–14       model, losses, metrics, training          benchmark, overfit test, plan     G6
 6 Train + select + freeze     15–21       training, evaluation, inference           best.pt → frozen_recipe.json,     G7
                                                                                     internal-test result (once)
 7 Hidden-test inference       22–26       inference, preprocessing, evaluation      results/submission/…/lung_mask.npy G8
 8 Report                      27–28       evaluation, visualization                 headline table, limitations       —
```

One path is shared by every image, so training and test data cannot drift apart:

```text
CT (HU) ─► preprocess_ct ─► 3D U-Net (sliding window) ─► restore_to_grid ─► threshold + post-processing ─► mask
          (clip, body crop,                               (exact inverse,      (frozen on validation
           2×2×3 mm, window)                               soft scores)         patients only)
```

Training, validation, the internal test and the hidden test all call this same chain. The code dependencies point
one way only:

```text
config ─► utils ─► geometry ─► dicom_reader, rtstruct_reader ─► preprocessing ─► augmentation, dataset
       ─► model, losses, metrics ─► evaluation ─► training, inference ─► data_analysis, visualization ─► notebook
```

## Repository structure and module roles

| Module | Role | Layer (may import) |
|---|---|---|
| `config/config.py` | All parameters (unit, rationale, provisional/target/frozen), `load_config`, `to_json` | stdlib |
| `src/utils.py` | Root discovery, seeding, hashing, environment report, MPS operator smoke test, run status, gates, decision log, experiment register, pytest runner | config |
| `src/geometry.py` | Slice normal and t_k, index↔LPS affine, axis codes, reorientation with affine update, `GridMapping` | — |
| `src/dicom_reader.py` | Header index, CT reconstruction (own sorting, HU once in float32), processed-case cache | geometry |
| `src/rtstruct_reader.py` | ROI matching, RTSTRUCT audit, rasterisation (inverse affine, even–odd), vertex→boundary QC, rt_utils comparison | geometry |
| `src/preprocessing.py` | Body mask, `preprocess_ct` (the single input-only preprocessing), `restore_to_grid`, hidden CT loader, phantom test | geometry |
| `src/data_analysis.py` | Metadata/RT audits, hidden inventory, reconstruction QC rows, anatomical orientation landmarks | dicom_reader, rtstruct_reader, preprocessing |
| `src/augmentation.py` | Synchronised physically plausible 3D augmentation (no L/R mirroring) | — |
| `src/dataset.py` | Site-stratified split, internal-test guard + access log, case loading, float16 RAM/disk cache, patch sampler | preprocessing, augmentation |
| `src/model.py` | Residual 3D U-Net, receptive field, parameter count, MPS benchmark, configuration selection | torch |
| `src/losses.py` | Soft Dice (ε, batch-level) + BCE | torch |
| `src/metrics.py` | Assignment Dice, sensitivity, precision, VS, HD95, ASSD, bootstrap CI, reliability/ECE | numpy/scipy |
| `src/training.py` | LR schedule, time estimate, overfit experiment, resumable training loop | dataset, evaluation, model, losses |
| `src/evaluation.py` | Sliding window, post-processing, per-patient evaluation, threshold sweep, calibration | dataset, preprocessing, metrics, model |
| `src/inference.py` | Frozen recipe, hidden-test prediction, staged predictions, approval-gated export, submission validator | evaluation, preprocessing |
| `src/visualization.py` | All figures (no module imports it) | any lower module |

**How duplication is avoided.**
- Training, validation, the internal test and the hidden test all call the same `preprocessing.preprocess_ct` and
  `preprocessing.restore_to_grid`.
- The notebook only calls functions; any code shown for teaching comes from `inspect.getsource`.
- The tests import the same functions.

**How the hidden test is protected.**
- Both hidden releases are read-only; hashes of every input file are recorded at the first inventory
  (`results/tables/hidden_hashes.json`, `results/tables/hidden_npy_hashes.json`).
- Predictions are staged in `results/predictions/`.
- `inference.export_masks` builds the deliverable as a copy, `results/submission/hidden_test_dataset/LUNG1-xxx/`
  (`ct.npy`, `pixdim.npy`, `lung_mask.npy`). It refuses unless the frozen recipe exists, a frozen
  `APPROVAL-HIDDEN-WRITE` row is in the decision log and the hashes match.
- Smoke runs write only to `work/smoke_masks/`.

**How the internal test is protected.** `dataset.guard_internal_test` raises before `work/frozen_recipe.json` exists
and logs every access in `results/tables/internal_test_access_log.csv`.

## How to run (from the project root)

```bash
# tests
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -m pytest -q tests/

# smoke run (5 training patients, tiny settings, < 15 min; never writes to hidden folders)
NB=notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb
PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/papermill $NB $NB -p MODE smoke -p PHASE_LIMIT 7 -p RUN_ID smoke_<id> \
    > work/logs/runs/smoke_<id>.log 2>&1

# full run (long; under caffeinate)
PYTORCH_ENABLE_MPS_FALLBACK=0 caffeinate -i nohup .venv/bin/papermill $NB $NB -p MODE full -p PHASE_LIMIT 7 \
    -p RUN_ID full_<id> > work/logs/runs/full_<id>.log 2>&1 &
```

**One notebook.** The project has exactly one notebook, `notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb`.
papermill executes it **in place** in a fresh kernel, so after the final run the notebook itself contains the
outputs of its final execution. Each run's text log is kept in `work/logs/runs/<run_id>.log`, and its section
status in `results/run_status/<run_id>.csv`. Edit the notebook directly in Jupyter or VS Code; every reusable
function lives in `src/`.

## Outputs

| What | Where |
|---|---|
| Gate records (G0–G8, `full`/`smoke` scope) | `results/gates/gate_<Gx>_<scope>.csv` |
| Decision log (append-only) · experiment register | `results/decision_log.csv` · `results/experiments.csv` |
| Tables (audits, split, benchmark, per-patient results) | `results/tables/` |
| Run status per run | `results/run_status/<run_id>.csv` |
| Orientation decision | `results/orientation_decision.md` |
| Figures (200 dpi) | `figures/` |
| Frozen recipe (committed copy) | `results/frozen_recipe.json` (`work/frozen_recipe.json` is the live one) |
| Staged hidden-test predictions | `results/predictions/<patient>/lung_mask.npy` |
| Submission audit | `results/submission_audit.csv` |
| Presentation material · instructor email (draft, never sent) | `results/presentation/` |

## Export procedure

1. Freeze the recipe (§21), which needs student approval G7.
2. Stage predictions (§23–24) and review the approval package (`results/tables/hidden_approval_package_full.csv`,
   `figures/hidden/`).
3. The student approves; the approval is recorded as `APPROVAL-HIDDEN-WRITE`.
4. §25 runs `inference.export_masks`.
5. §26 runs `inference.validate_submission`, which writes `results/submission_audit.csv` and gate G8.

No standalone single-file notebook is built (Q7 default: package + central notebook).
