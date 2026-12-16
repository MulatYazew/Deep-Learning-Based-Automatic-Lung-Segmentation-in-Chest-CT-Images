# Decision log

Generated from `results/decision_log.csv`, which also holds the alternatives considered, the evidence and the
justification of each row. `APPROVAL-*` rows record the author's sign-offs. Rows are never deleted: a changed
decision gets a new versioned row and the old one is marked superseded.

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
| APPROVAL-STRUCTURE | 2026-12-16 | frozen | Spec v3 migration to src/ package + central notebook; .venv; CLAUDE.md saved; data root dataset/; processed cases in dataset/processed/cases; data_analysis may import preprocessing (body mask); no standalone export (Q7 default) | refactor first |
| D-STRUCTURE | 2026-12-16 | frozen | Adaptations of the CLAUDE.md v3 structure to this repository | data root dataset/ (not data/); hidden release dataset/hidden_test_nifti/<LUNG1-xxx>/CT.nii.gz (no ct.npy/pixdim.npy; spacing from NIfTI zooms); processed cases dataset/processed/cases/; tables in results/tables/; data_analysis imports preprocessing (body mask for landmarks); evaluation imports dataset (guarded case loading for references); inverse resampling with ndi.affine_transform (= map_coordinates with an affine coordinate map, explicit output_shape); model-ready cache quantised to float16 inside preprocess_ct so training and inference inputs are bit-identical; old inline notebook archived as notebooks/archive/phase1_original.*; no standalone export (Q7 default) |
| D-HU-OUTLIERS | 2026-12-16 | frozen | Mean lung HU above −650 HU in some patients: error or anatomy? | accept; no exclusion (volume/HU are never exclusion rules) |
| D-SPACING | 2026-12-16 | provisional | Target spacing | ≈2.0×2.0×3.0 mm (exact zoom n_in/n_out) |
| D-CROP | 2026-12-16 | provisional | Crop rule | body (> −500 HU) bounding box + 10 mm |
| D-HUCLIP | 2026-12-16 | provisional | HU clipping | clip to [−1024, 1000] before windowing |
| D-WINDOW | 2026-12-16 | provisional | Intensity window | [−1000, 400] HU → [0, 1] |
| D-SPLIT | 2026-12-16 | frozen | Patient split | site-stratified 27 train / 9 val; 24 LCTSC-Test internal test |
| D-AUG | 2026-12-16 | provisional | Augmentation set | {"aug_p_rot": 0.3, "aug_rot_cc_deg": 10.0, "aug_rot_other_deg": 5.0, "aug_p_scale": 0.3, "aug_scale": [0.9, 1.1], "aug_p_noise": 0.3, "aug_noise_sigma_hu": 15.0, "aug_p_blur": 0.15, "aug_blur_sigma_vox": [0.5, 1.0], "aug_p_contrast": 0.3, "aug_contrast": [0.9, 1.1], "aug_p_offset": 0.3, "aug_offset_hu": 20.0} |
| D-WORKERS | 2026-12-16 | provisional | DataLoader workers | num_workers = 0 |
| D-ARCH | 2026-12-16 | provisional | Architecture, patch and batch | ResUNet3D base 16, 4 levels, patch [128, 128, 64], batch 2 |
| D-LOSS | 2026-12-16 | provisional | Loss | 0.5·(1−SoftDice_ε=1e-5, batch-level) + 0.5·BCEWithLogits |
| D-OPTIM | 2026-12-16 | provisional | Optimiser and schedule | AdamW lr 0.001, wd 1e-05, warm-up 300 it, cosine to 1e-05, clip 1.0, float32 |
| D-CLEANUP | 2026-12-16 | frozen | Which non-essential files to remove from the project folder (user request)? | Removed: work/cases duplicate, stale/smoke cache entries, smoke masks/checkpoint/recipe/figures/tables, superseded run records (p1_full, p3_full v1-v4, smoke_01), pre-suffix tables (rtstruct_audit.csv, flip_demo.json), notebooks/archive (still in git history 88d92ef), empty folders, .DS_Store. Never touched: raw/processed data, hidden-test folders, full-run cache/checkpoints/logs, gate CSVs, decision log, access log. |
| D-ONE-NOTEBOOK | 2026-12-16 | frozen | How many notebook files the project keeps (student request) | Exactly one notebook (notebooks/LCTSC_3D_UNet_Lung_Segmentation.ipynb), no jupytext pair; papermill executes it in place (fresh kernel), so the submitted notebook holds its final outputs; per-run evidence = text log work/logs/runs/<run_id>.log + results/run_status/<run_id>.csv |
| D-ORIENT-STATS | 2026-12-16 | provisional | Correct statistic for the reliability of the hidden-test orientation vote (audit) | Gate statistic = P(X >= floor(n/2)+1) at the one-sided 95 % Clopper-Pearson bound, threshold 1e-3 unchanged; LR and SI fail it -> G3 check fails unless APPROVAL-G3-V2; verdict stays PROVISIONAL; instructor asked |
| D-TIME-OVERRUN.v3 | 2026-12-16 | provisional | Measured training time exceeds the time estimate (6 h budget) | continue the approved run unchanged; G6 gets a measured-time check that fails unless APPROVAL-BUDGET-EXT; estimator training.estimate_from_log; epoch log now stamps wall_end |
| D-EXPORT-FAILCLOSED | 2026-12-16 | frozen | Behaviour of the submission export when a patient is missing or invalid | export_masks validates every patient with a CT (staged mask present; 3-D, uint8, finite, binary, non-empty, shape of the delivered CT) before writing anything; refuses to overwrite; builds in a temporary folder and renames atomically; re-verifies hashes |
| D-LABEL-INTERP-MEASURED | 2026-12-16 | provisional | Measured cost of nearest vs linear+threshold training targets on the G4 resolution ceiling | No change: evidence for D-LABEL-INTERP. Choice between keeping the checkpoint (APPROVAL-LABEL-INTERP) and retraining with nearest remains the student's. |
| APPROVAL-STOP-RUN | 2026-12-16 | frozen | Stop run full_20261216_1701 after epoch 32 and before section 20? | Stop after the last epoch, before section 20. |
| APPROVAL-LABEL-INTERP | 2026-12-16 | frozen | Keep the checkpoint trained on linear + 0.5-threshold resampled targets? | Keep the checkpoint. Report as a deviation from assignment line 31, not as compliance. Submitted masks still follow line 31 (soft scores interpolated, thresholded on the delivered grid). |
| D-LABEL-INTERP.v2 | 2026-12-16 | frozen | How the categorical reference mask is resampled to the model grid for training targets | linear_threshold for the existing checkpoint (config option label_interp; 'nearest' available for future training). Documented as a deviation from line 31. |
| APPROVAL-G3-V2 | 2026-12-16 | frozen | Accept the provisional orientation directions of the hidden release (no qform/sform; landmark statistic above the pre-set 1e-3 at the 95 % bound)? | Accept as a documented limitation; ask the instructor (assignment lines 25, 39). Directions affect what the network sees, never where the mask is written. |
| APPROVAL-BUDGET-EXT | 2026-12-16 | frozen | Accept the measured training time above the approved 6.0 h budget? | Accept. Report the measured elapsed time and its cause. |
| D-HIDDEN-007 | 2026-12-16 | frozen | LUNG1-007 has CT.nii.gz but no ct.npy: what is submitted? | Predict from LUNG1-007/CT.nii.gz on its array as loaded; submit pixdim.npy (original), lung_mask.npy and NOTE.txt; never create a ct.npy. Identity of the releases is NOT claimed for 007. |
| D-POST-PREREG.v2 | 2026-12-16 | frozen | Threshold and post-processing candidates and selection rule, fixed before any post-processed validation Dice exists | Reference volume V = foreground voxels of the thresholded prediction before post-processing, on the delivered grid; components are 26-connected. keep2 keeps the 2 largest components among those >= 1 % of V; size_filter removes every component < 1 % of V (no count cap); an empty prediction is returned unchanged by every rule. Threshold: 0.5 unless another value of the sweep gains > 0.002 mean validation Dice (post-processing none). Post-processing at that threshold: highest mean validation Dice on the 9 validation patients; if keep2 and size_filter differ by < 0.002, choose size_filter. Threshold and post-processing are recorded together. |
| D-REFERENCE-CODE | 2026-12-16 | frozen | Which code produced the checkpoint (reference for the equivalence check)? | Reference = commit 7dad0cd with that one line reverted (saved for the check); all 17 hashes verified. |

## Superseded

| ID | Date | Status | Question | Decision |
|---|---|---|---|---|
| D-TIME-OVERRUN | 2026-12-16 | superseded | Measured training time exceeds the time estimate (6 h budget) | continue the approved run; report the overrun to the student (≈ +0.8 h) instead of hiding it |
| D-TIME-OVERRUN.v2 | 2026-12-16 | superseded | Measured training time exceeds the time estimate (6 h budget) | continue the approved run unchanged; do not cut the cosine schedule; any extra (re)training needs the student's approval |
| D-POST-PREREG | 2026-12-16 | superseded | Post-processing candidate set and decision rule, pre-registered BEFORE any post-processing evaluation (written while training was at epoch 3; no post-processed validation Dice has been computed) | Threshold first, by the existing rule (0.5 unless another threshold gains > 0.002 mean validation Dice). Then a post-processing candidate is adoptable only if it raises the mean validation Dice over none and lowers no patient by > 0.005. If both keep_2 and size_filter are adoptable and differ by < 0.002 mean validation Dice, choose size_filter; otherwise choose the adoptable candidate with the higher mean. If neither is adoptable, choose none. |
| D-LABEL-INTERP | 2026-12-16 | superseded | How the categorical reference mask is resampled to the model grid for training targets | Implemented both (preprocessing.forward_label method=...); config.label_interp stays 'linear_threshold' because that is what the trained checkpoint used; G4 reports both round trips and fails its new check unless APPROVAL-LABEL-INTERP (keep, documented) - or retrain with 'nearest' (needs approval, ~6.8 h) |
