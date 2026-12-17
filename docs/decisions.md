# Decision log

Generated from `results/decision_log.csv`, which also holds the alternatives considered, the evidence and the
justification of each row. `APPROVAL-*` rows record sign-offs given before the pipeline became fully
automatic (D-AUTOMATION). Rows are never deleted: a changed decision gets a new versioned row and the old
one is marked superseded.

## Active decisions

| ID | Date | Status | Question | Decision |
|---|---|---|---|---|
| D-RASTER | 2026-12-16 | frozen | How are RTSTRUCT contours rasterised? | vertices → inverse affine → skimage.draw.polygon (voxel centres inside), even–odd XOR per slice, CLOSED_PLANAR only, ROI names normalised to lungl/lungr |
| D-G3-ATTEMPT1 | 2026-12-16 | frozen | G3 first attempt: landmark criterion | replace primary LR rule by heart-offset rule (53/60 on LCTSC, scratch prototype); criterion per rule >=85% accuracy and binomial P(hidden majority wrong)<1e-3 |
| D-ORIENT | 2026-12-16 | provisional | Canonical array orientation and hidden-test axis directions | canonical = hidden layout LAS; LCTSC arrays reoriented by explicit permutation/flips from native LPS codes; hidden arrays never re-indexed |
| APPROVAL-G0 | 2026-12-16 | frozen | G0: no exclusions | no patient excluded |
| APPROVAL-G2 | 2026-12-16 | frozen | QC gallery reviewed | approved |
| APPROVAL-G3 | 2026-12-16 | frozen | Hidden-test orientation verdict | LAS, PROVISIONAL approved |
| APPROVAL-G5 | 2026-12-16 | frozen | Patient split | approved |
| APPROVAL-G6 | 2026-12-16 | frozen | Training time budget and auto-start | 6 h overnight training; auto-start once G4-G6 critical checks pass with the pre-stated selection rule |
| APPROVAL-STRUCTURE | 2026-12-16 | frozen | Spec v3 migration to src/ package + central notebook; .venv; data root dataset/; processed cases in dataset/processed/cases; data_analysis may import preprocessing (body mask); no standalone export (Q7 default) | refactor first |
| D-STRUCTURE | 2026-12-16 | frozen | Adaptations of the planned v3 structure to this repository | data root dataset/ (not data/); hidden release dataset/hidden_test_nifti/<LUNG1-xxx>/CT.nii.gz (no ct.npy/pixdim.npy; spacing from NIfTI zooms); processed cases dataset/processed/cases/; tables in results/tables/; data_analysis imports preprocessing (body mask for landmarks); evaluation imports dataset (guarded case loading for references); inverse resampling with ndi.affine_transform (= map_coordinates with an affine coordinate map, explicit output_shape); model-ready cache quantised to float16 inside preprocess_ct so training and inference inputs are bit-identical; old inline notebook archived as notebooks/archive/phase1_original.*; no standalone export (Q7 default) |
| D-HU-OUTLIERS | 2026-12-16 | frozen | Mean lung HU above −650 HU in some patients: error or anatomy? | accept; no exclusion (volume/HU are never exclusion rules) |
| D-CROP | 2026-12-16 | provisional | Crop rule | body (> −500 HU) bounding box + 10 mm |
| D-HUCLIP | 2026-12-16 | provisional | HU clipping | clip to [−1024, 1000] before windowing |
| D-WINDOW | 2026-12-16 | provisional | Intensity window | [−1000, 400] HU → [0, 1] |
| D-LOSS | 2026-12-16 | provisional | Loss | 0.5·(1−SoftDice_ε=1e-5, batch-level) + 0.5·BCEWithLogits |
| D-CLEANUP | 2026-12-16 | frozen | Which non-essential files to remove from the project folder (user request)? | Removed: work/cases duplicate, stale/smoke cache entries, smoke masks/checkpoint/recipe/figures/tables, superseded run records (p1_full, p3_full v1-v4, smoke_01), pre-suffix tables (rtstruct_audit.csv, flip_demo.json), notebooks/archive (still in git history 88d92ef), empty folders, .DS_Store. Never touched: raw/processed data, hidden-test folders, full-run cache/checkpoints/logs, gate CSVs, decision log, access log. |
| D-ONE-NOTEBOOK | 2026-12-16 | frozen | How many notebook files the project keeps (author request) | Exactly one notebook (notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb), no jupytext pair; papermill executes it in place (fresh kernel), so the submitted notebook holds its final outputs; per-run evidence = text log work/logs/runs/<run_id>.log + results/run_status/<run_id>.csv |
| D-ORIENT-STATS | 2026-12-16 | provisional | Correct statistic for the reliability of the hidden-test orientation vote (audit) | Gate statistic = P(X >= floor(n/2)+1) at the one-sided 95 % Clopper-Pearson bound, threshold 1e-3 unchanged; LR and SI fail it -> G3 check fails unless APPROVAL-G3-V2; verdict stays PROVISIONAL; instructor asked |
| D-TIME-OVERRUN.v3 | 2026-12-16 | provisional | Measured training time exceeds the time estimate (6 h budget) | continue the approved run unchanged; G6 gets a measured-time check that fails unless APPROVAL-BUDGET-EXT; estimator training.estimate_from_log; epoch log now stamps wall_end |
| D-EXPORT-FAILCLOSED | 2026-12-16 | frozen | Behaviour of the submission export when a patient is missing or invalid | export_masks validates every patient with a CT (staged mask present; 3-D, uint8, finite, binary, non-empty, shape of the delivered CT) before writing anything; refuses to overwrite; builds in a temporary folder and renames atomically; re-verifies hashes |
| D-LABEL-INTERP-MEASURED | 2026-12-16 | provisional | Measured cost of nearest vs linear+threshold training targets on the G4 resolution ceiling | No change: evidence for D-LABEL-INTERP. Choice between keeping the checkpoint (APPROVAL-LABEL-INTERP) and retraining with nearest remains the author's. |
| APPROVAL-STOP-RUN | 2026-12-16 | frozen | Stop run full_20261216_1701 after epoch 32 and before section 20? | Stop after the last epoch, before section 20. |
| APPROVAL-LABEL-INTERP | 2026-12-16 | frozen | Keep the checkpoint trained on linear + 0.5-threshold resampled targets? | Keep the checkpoint. Report as a deviation from assignment line 31, not as compliance. Submitted masks still follow line 31 (soft scores interpolated, thresholded on the delivered grid). |
| APPROVAL-G3-V2 | 2026-12-16 | frozen | Accept the provisional orientation directions of the hidden release (no qform/sform; landmark statistic above the pre-set 1e-3 at the 95 % bound)? | Accept as a documented limitation; ask the instructor (assignment lines 25, 39). Directions affect what the network sees, never where the mask is written. |
| APPROVAL-BUDGET-EXT | 2026-12-16 | frozen | Accept the measured training time above the approved 6.0 h budget? | Accept. Report the measured elapsed time and its cause. |
| D-HIDDEN-007 | 2026-12-16 | frozen | LUNG1-007 has CT.nii.gz but no ct.npy: what is submitted? | Predict from LUNG1-007/CT.nii.gz on its array as loaded; submit pixdim.npy (original), lung_mask.npy and NOTE.txt; never create a ct.npy. Identity of the releases is NOT claimed for 007. |
| D-POST-PREREG.v2 | 2026-12-16 | frozen | Threshold and post-processing candidates and selection rule, fixed before any post-processed validation Dice exists | Reference volume V = foreground voxels of the thresholded prediction before post-processing, on the delivered grid; components are 26-connected. keep2 keeps the 2 largest components among those >= 1 % of V; size_filter removes every component < 1 % of V (no count cap); an empty prediction is returned unchanged by every rule. Threshold: 0.5 unless another value of the sweep gains > 0.002 mean validation Dice (post-processing none). Post-processing at that threshold: highest mean validation Dice on the 9 validation patients; if keep2 and size_filter differ by < 0.002, choose size_filter. Threshold and post-processing are recorded together. |
| D-REFERENCE-CODE | 2026-12-16 | frozen | Which code produced the checkpoint (reference for the equivalence check)? | Reference = commit 7dad0cd with that one line reverted (saved for the check); all 17 hashes verified. |
| D-AUTOMATION | 2026-12-17 | frozen | Human sign-offs or automatic checks? | Every approval gate is replaced by an automatic, pre-stated criterion; the pipeline continues when all critical checks pass. Earlier approval rows remain as history. |
| D-OVERNIGHT-RUN | 2026-12-17 | frozen | What to do with the unplanned overnight runs (recipe auto-frozen at 00:20; second full run 23:47-07:33 re-benchmarked and trained epochs 32-52 at patch 64x64x32)? | Archive recipe, overnight tables, figures, last.pt (epoch 52) and the full epoch log in work/archive/overnight_20261217/; restore benchmark, plan and overfit tables from git; rows of the overnight run superseded; re-freeze through the current pipeline with the same checkpoint. |
| D-RETRAIN | 2026-12-17 | frozen | Keep the 16 December checkpoint or train a new model from scratch with the current code? | retrain from scratch with the current code; old checkpoint, epoch log and training-time code archived in work/archive/model_20261216/ |
| D-LABEL-INTERP.v3 | 2026-12-17 | frozen | How the categorical reference mask is resampled to the model grid for training targets | nearest neighbour (config.label_interp = 'nearest'); linear + threshold measured for comparison only |
| D-FINAL-MODEL | 2026-12-17 | frozen | Which model is submitted, given the deadline (23:59, 17 Dec 2026)? | A: full run now with the current code (MODE full, PHASE_LIMIT 7, nearest-neighbour targets, 36/24 designated split, training plan as the pipeline computes it); started manually by the author in VS Code |
| D-QC-NAMES.v2 | 2026-12-17 | frozen | Names of the quality checks | data_audit, ct_reconstruction, mask_rasterisation, hidden_orientation, preprocessing, patient_split, training_budget, frozen_recipe (was internal_test), submission |
| D-SPACING.v2 | 2026-12-17 | provisional | Target spacing | ≈2.0×2.0×3.0 mm (exact zoom n_in/n_out) |
| D-SPLIT.v2 | 2026-12-17 | frozen | Patient split | LCTSC-Train-* = training (36); LCTSC-Test-* = validation (24); hidden LUNG1-* = test |
| D-AUG.v2 | 2026-12-17 | provisional | Augmentation set | {"aug_p_rot": 0.3, "aug_rot_cc_deg": 10.0, "aug_rot_other_deg": 5.0, "aug_p_scale": 0.3, "aug_scale": [0.9, 1.1], "aug_p_noise": 0.3, "aug_noise_sigma_hu": 15.0, "aug_p_blur": 0.15, "aug_blur_sigma_vox": [0.5, 1.0], "aug_p_contrast": 0.3, "aug_contrast": [0.9, 1.1], "aug_p_offset": 0.3, "aug_offset_hu": 20.0} |
| D-WORKERS.v3 | 2026-12-17 | provisional | DataLoader workers | num_workers = 0 |
| D-ARCH.v3 | 2026-12-17 | provisional | Architecture, patch and batch | ResUNet3D base 16, 4 levels, patch [96, 96, 48], batch 2 |
| D-OPTIM.v3 | 2026-12-17 | provisional | Optimiser and schedule | AdamW lr 0.001, wd 1e-05, warm-up 300 it, cosine to 1e-05, clip 1.0, float32 |
| D-THRESHOLD.v2 | 2026-12-17 | provisional | Inference threshold | 0.5 |
| D-POST.v2 | 2026-12-17 | provisional | Post-processing | size_filter |
| D-CHECKPOINT.v2 | 2026-12-17 | provisional | Checkpoint | best.pt |

## Superseded

| ID | Date | Status | Question | Decision |
|---|---|---|---|---|
| D-SPACING | 2026-12-16 | superseded | Target spacing | ≈2.0×2.0×3.0 mm (exact zoom n_in/n_out) |
| D-SPLIT | 2026-12-16 | superseded | Patient split | site-stratified 27 train / 9 val; 24 LCTSC-Test internal test |
| D-AUG | 2026-12-16 | superseded | Augmentation set | {"aug_p_rot": 0.3, "aug_rot_cc_deg": 10.0, "aug_rot_other_deg": 5.0, "aug_p_scale": 0.3, "aug_scale": [0.9, 1.1], "aug_p_noise": 0.3, "aug_noise_sigma_hu": 15.0, "aug_p_blur": 0.15, "aug_blur_sigma_vox": [0.5, 1.0], "aug_p_contrast": 0.3, "aug_contrast": [0.9, 1.1], "aug_p_offset": 0.3, "aug_offset_hu": 20.0} |
| D-WORKERS | 2026-12-16 | superseded | DataLoader workers | num_workers = 0 |
| D-ARCH | 2026-12-16 | superseded | Architecture, patch and batch | ResUNet3D base 16, 4 levels, patch [128, 128, 64], batch 2 |
| D-OPTIM | 2026-12-16 | superseded | Optimiser and schedule | AdamW lr 0.001, wd 1e-05, warm-up 300 it, cosine to 1e-05, clip 1.0, float32 |
| D-TIME-OVERRUN | 2026-12-16 | superseded | Measured training time exceeds the time estimate (6 h budget) | continue the approved run; report the overrun to the author (≈ +0.8 h) instead of hiding it |
| D-TIME-OVERRUN.v2 | 2026-12-16 | superseded | Measured training time exceeds the time estimate (6 h budget) | continue the approved run unchanged; do not cut the cosine schedule; any extra (re)training needs the author's approval |
| D-POST-PREREG | 2026-12-16 | superseded | Post-processing candidate set and decision rule, pre-registered BEFORE any post-processing evaluation (written while training was at epoch 3; no post-processed validation Dice has been computed) | Threshold first, by the existing rule (0.5 unless another threshold gains > 0.002 mean validation Dice). Then a post-processing candidate is adoptable only if it raises the mean validation Dice over none and lowers no patient by > 0.005. If both keep_2 and size_filter are adoptable and differ by < 0.002 mean validation Dice, choose size_filter; otherwise choose the adoptable candidate with the higher mean. If neither is adoptable, choose none. |
| D-LABEL-INTERP | 2026-12-16 | superseded | How the categorical reference mask is resampled to the model grid for training targets | Implemented both (preprocessing.forward_label method=...); config.label_interp stays 'linear_threshold' because that is what the trained checkpoint used; G4 reports both round trips and fails its new check unless APPROVAL-LABEL-INTERP (keep, documented) - or retrain with 'nearest' (needs approval, ~6.8 h) |
| D-LABEL-INTERP.v2 | 2026-12-16 | superseded | How the categorical reference mask is resampled to the model grid for training targets | linear_threshold for the existing checkpoint (config option label_interp; 'nearest' available for future training). Documented as a deviation from line 31. |
| D-QC-NAMES | 2026-12-16 | superseded | Names of the quality checks | checks: G0 -> data_audit; G1 -> ct_reconstruction; G2 -> mask_rasterisation; G3 -> hidden_orientation; G4 -> preprocessing; G5 -> patient_split; G6 -> training_budget; G7 -> internal_test; G8 -> submission. Approvals: APPROVAL-G0 -> APPROVAL-DATA-AUDIT; APPROVAL-G2 -> APPROVAL-QC-GALLERY; APPROVAL-G3 -> APPROVAL-ORIENTATION-FIGURES; APPROVAL-G3-V2 -> APPROVAL-ORIENTATION-RISK; APPROVAL-G5 -> APPROVAL-SPLIT; APPROVAL-G6 -> APPROVAL-TRAINING-BUDGET; APPROVAL-G7 -> APPROVAL-FROZEN-RECIPE |
| D-WORKERS.v2 | 2026-12-16 | superseded | DataLoader workers | num_workers = 0 |
| D-ARCH.v2 | 2026-12-17 | superseded | Architecture, patch and batch | ResUNet3D base 16, 4 levels, patch [64, 64, 32], batch 2 |
| D-OPTIM.v2 | 2026-12-17 | superseded | Optimiser and schedule | AdamW lr 0.001, wd 1e-05, warm-up 300 it, cosine to 1e-05, clip 1.0, float32 |
| D-THRESHOLD | 2026-12-17 | superseded | Inference threshold | 0.5 |
| D-POST | 2026-12-17 | superseded | Post-processing | largest-2-components |
| D-CHECKPOINT | 2026-12-17 | superseded | Checkpoint | best.pt |
