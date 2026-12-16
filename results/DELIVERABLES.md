# Deliverables index (CLAUDE.md §1)

Status legend: ✅ present · ⏳ produced by a later phase/approval · ➖ not required (decision cited).

| # | Deliverable | Path | Status |
|---|---|---|---|
| D1 | Modular Python package | `src/*.py`, `config/config.py` | ✅ |
| D2 | Central notebook + jupytext pair | `notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb` / `.py` (old inline version archived: `notebooks/archive/phase1_original.*`) | ✅ |
| D3 | Automated tests | `tests/` (conftest + 7 test files) | ✅ |
| D4 | README | `README.md` | ✅ |
| D5 | Requirements (ranges) + lock | `requirements.txt`, `requirements-lock.txt` | ✅ |
| D6 | Frozen checkpoint + frozen recipe | `work/checkpoints/final.pt`, `work/frozen_recipe.json` (committed copy `results/frozen_recipe.json`) | ⏳ end of training (§21a) |
| D7 | Training/experiment logs | `work/logs/` (epoch CSV `train_full_epochs.csv`, papermill runs `work/logs/runs/`) | ⏳ |
| D8 | Staged hidden-test predictions | `results/predictions/<patient>/lung_mask.npy` | ⏳ after G7 approval |
| D9 | Submitted hidden-test masks | `dataset/hidden_test_nifti/<patient>/lung_mask.npy` | ⏳ after `APPROVAL-HIDDEN-WRITE` |
| D10 | Submission audit | `results/submission_audit.csv` | ⏳ |
| D11 | Gate records | `results/gates/gate_<Gx>_<scope>.csv` | ✅ G0–G5 full; G6–G8 ⏳ |
| D12 | Decision log · experiment register | `results/decision_log.csv` · `results/experiments.csv` | ✅ / ⏳ |
| D13 | MPS operator smoke test · benchmark | `results/tables/device_smoke_test.csv` · `results/tables/mps_benchmark.csv` | ✅ / ⏳ |
| D14 | Orientation decision report | `results/orientation_decision.md` | ✅ |
| D15 | Result tables | `results/tables/` | ✅ data-prep tables; results ⏳ |
| D16 | Run-status reports | `results/run_status/<run_id>.csv` | ✅ |
| D17 | Figures (200 dpi) | `figures/` | ✅ QC/orientation/EDA/preprocessing/augmentation; results ⏳ |
| D18 | Presentation outline | `results/presentation/presentation_outline.md` | ⏳ needs measured results |
| D19 | ≥ 25 examiner questions | `results/presentation/exam_questions.md` | ⏳ needs measured results |
| D20 | Instructor email (draft only, never sent) | `results/presentation/email_to_instructor_DRAFT.md` | ✅ |
| D21 | Standalone-notebook export | — | ➖ not required (Q7 default, `D-STRUCTURE`) |
| D22 | Environment record · this index | `results/environment.json` · `results/DELIVERABLES.md` | ✅ |
