# Presentation outline — 11 slides, 10 minutes

The numbers come from this project's files (paths given on each slide). A ⟨PENDING …⟩ slot is filled only from the
named table once training and the approved evaluations have run. It is never estimated.

| # | Slide | Time |
|---|---|---|
| 1 | Problem & data | 0:45 |
| 2 | CT physics & HU | 0:50 |
| 3 | Geometry & alignment | 1:15 |
| 4 | Hidden-test orientation | 1:00 |
| 5 | Preprocessing & resolution ceiling | 1:00 |
| 6 | Model & hardware | 1:00 |
| 7 | Training & validation protocol | 0:50 |
| 8 | Results | 1:00 |
| 9 | Qualitative analysis & augmentation rationale | 0:50 |
| 10 | Limitations | 0:40 |
| 11 | Improvement & software design | 0:30 |

---

## 1 Problem & data (0:45)
- **Task:** 3D segmentation of `Lung_L ∪ Lung_R` in chest CT. The network is a residual 3D U-Net trained **from
  random initialisation**, on LCTSC data only.
- **Data:**
  - LCTSC: 60 patients, 3 institutions (20 each), 1 CT + 1 RTSTRUCT per patient. Slice spacing 2.0–3.0 mm; in-plane
    0.98–1.37 mm; 103–279 slices.
  - Hidden test: 10 NSCLC-Radiomics CTs (`LUNG1-001…010`, 88–134 slices of 3 mm). Different institution and
    disease, so this is a domain shift.
- **Metric:** 3D Dice once per patient on the delivered grid, then the mean over patients. In the worked example,
  per-patient Dice of 1 and 0 average to 0.5, whereas pooling voxels gives ≈ 0.952 and hides the failure.
- *Speaker note:* "A geometric error ruins the score even with a perfect network, so I verified geometry before
  learning."

## 2 CT physics & HU (0:50)
- **HU = slope·SV + intercept.** Applied once, in float32; the measured max |Δ| vs pydicom's LUT is 0 HU (G1).
- **Window [−1000, 400] HU → [0, 1]**, a fixed physical scale (Lab L10). Windowing ≠ normalisation (Lab L08).
- **Clip to [−1024, 1000]** = the exact range of the hidden release (D-HUCLIP).
- Figure: `figures/01_data/two_windows.png`, `figures/01_data/hu_hist_lung_per_site.png`.
- *Speaker note:* why not z-score per volume → HU is calibrated; z-scoring would remove physical meaning.

## 3 Geometry & alignment (1:15)
- **Slice order** by $t_k=\mathbf n\cdot\mathbf p_k$ (Lab L01), not by file name. The affine round trip is
  1.1 × 10⁻¹³ voxels; the IPP reproduction error is 3 × 10⁻⁵ mm (G1).
- **Rasterisation:** vertices → $A^{-1}$; even–odd fill. Vertex→boundary median ≤ 0.375 voxel and p95 ≤ 0.515 voxel;
  L/R via the affine correct 60/60 (G2).
- **rt_utils** agrees with our masks (Dice 0.993–0.997 on 5 patients) only in the same slice order; reversing the
  order gives 0.55–0.69. Agreement is not proof: the physical checks are.
- **Equal shape ≠ alignment:** flipping the mask of `Test-S1-101` keeps its shape but gives Dice 0.659 (S–I flip) and
  0.732 (L–R flip).
- Figure: `figures/01_data/qc_gallery_01.png`.

## 4 Hidden-test orientation (1:00)
- The NIfTI has `qform = sform = 0`, so the header holds no orientation. nibabel's "LAS" is just a fallback.
- **Anatomical rules validated on 60 LCTSC CTs:** LR axis 60/60; posterior bone 59/60; heart left 55/60; lung centroid
  inferior 56/60.
- **Hidden votes:** LAS 9/10 (LR), 10/10 (AP, SI). **Corrected:** P(majority wrong) = P(X ≥ 6), X ~ Bin(10, p):
  LR 5.2 × 10⁻⁵ at p̂, **2.5 × 10⁻³** at the 95 % upper bound of p, above the pre-set 10⁻³. The old 1.8 × 10⁻⁹ was
  P(X ≥ 9), mislabelled. The threshold is kept, so the verdict stays provisional with an explicit decision.
  Independence is doubtful (LUNG1-009: hilar mass mistaken for heart).
- **Voxel correspondence by equality:** delivered `ct.npy` = NIfTI array under the identity, and only the identity, of
  48 transforms; `pixdim.npy` = zooms ⟨PENDING: the `.npy` release is not yet on disk⟩. Hidden arrays are never
  re-indexed, so a vote cannot misalign voxels. A wrong *direction* would mirror the anatomy the network sees.
- The first attempt failed the gate (right-lung-larger rule, 45/60). It was replaced and documented (D-G3-ATTEMPT1).
- Figure: `figures/02_geometry/hidden_vs_train_canonical.png`. Report: `results/orientation_decision.md`.

## 5 Preprocessing & resolution ceiling (1:00)
- **Pipeline** (`preprocess_ct`): reorient → clip → body crop (+10 mm) → resample to ≈ 2×2×3 mm (centre-aligned,
  explicit shape) → window → pad. **One function** for training, validation and inference.
- **Round trip** on 36 development patients: mean **0.9879** (min 0.9845) with linear+threshold targets, which the
  checkpoint used; **0.9866** (min 0.9820) with nearest-neighbour targets, which the assignment prescribes. That is the
  best Dice any model can reach on this grid. Both are WARN against the 0.99 target; the cause is partial volume only.
  Centroid shift ≤ 0.58 mm; phantom identity exact. The deviation from nearest is disclosed (D-LABEL-INTERP).
- **Crop safety:** 0 lung voxels cut in 60 patients. **Training path = inference path:** max |Δ| = 0.
- Figure: `figures/03_preprocessing/resolution_ceiling.png`, `figures/03_preprocessing/roundtrip_worst3.png`.

## 6 Model & hardware (1:00)
- **Architecture:** residual 3D U-Net, 4 levels, 16→128 channels, InstanceNorm, 1,423,841 parameters, theoretical
  receptive field 82 voxels.
- **MPS benchmark** (Apple M4, 9 configurations): batch 2 × 128×128×64 → 3.04 s/it, 5.3 GB peak, within the 9.6 GB
  limit. 160×160×64 at batch 2 → 5.45 s/it, too few iterations for the budget.
- **Overfit test:** one patient reaches Dice 0.971 after 250 iterations. This shows learnability, not generalisation.
- Figure: `figures/05_model/mps_benchmark.png`, `figures/05_model/overfit_overlay.png`.

## 7 Training & validation protocol (0:50)
- **Split:** 27 train / 9 validation (3 per site, seed 20261216). The 24 LCTSC-Test patients form the internal test,
  locked by a guard until the recipe is frozen.
- **Loss:** 0.5(1 − soft Dice) + 0.5 BCE. **Optimiser:** AdamW 1e-3, warm-up + cosine, 32 epochs × 200 iterations.
- **Time:** measured wall clock 760 s per epoch (3.64 s/it + validation + checkpoint) → **6.75 h** vs the approved
  6.0 h and the benchmark's 5.89 h. The benchmark had omitted sampling, augmentation and host→device copies. Cosine
  schedule not cut; reported openly (D-TIME-OVERRUN.v3); G6 now checks the measured time.
- **Selection:** mean validation Dice only. Threshold and post-processing are frozen on validation before any test.
- Figure: `figures/06_training/learning_curves.png` ⟨PENDING: produced at the end of training⟩.

## 8 Results (1:00)
- **HEADLINE — internal test (n = 24, evaluated once after freezing):** mean ± SD, median, 95 % patient-bootstrap CI,
  per-site breakdown ⟨PENDING `results/tables/internal_test_summary.csv`; only after APPROVAL-G7⟩.
- **Validation (n = 9), an optimistic development estimate:** the same 9 patients chose checkpoint, threshold and
  post-processing. Mean Dice ⟨PENDING `results/tables/validation_summary_full.csv`⟩, CI ⟨PENDING⟩, HD95 ⟨PENDING⟩ mm.
- **Resolution ceiling:** G4 round-trip Dice 0.988 (min 0.985; nearest targets 0.987 / 0.982) at 2 × 2 × 3 mm, an upper bound for a model trained on
  binarised 2 mm targets; gap to the internal test ⟨PENDING `results/tables/headline_results.csv`⟩.
- **Post-processing:** none / keep_2 / size_filter, decided by a rule pre-registered before evaluation (D-POST-PREREG)
  ⟨PENDING selected rule⟩.
- **Hidden test:** sanity statistics only (volumes, components, overlays). There is **no** hidden-test Dice.
- Figures: `figures/07_validation/validation_dice_strip.png`, `figures/08_internal_test/internal_test_dice_strip.png`.

## 9 Qualitative analysis & augmentation rationale (0:50)
- Best, median and worst validation cases, with FP/FN maps. Failure modes classified with the Lab L11 list
  ⟨PENDING `figures/07_validation/validation_best_median_worst.png`⟩.
- **Augmentation:**
  - rotation ±10°/±5° in mm space, scaling 0.9–1.1, noise ≤ 15 HU, contrast ±10 %, offset ±20 HU;
  - **no L/R mirroring** (it would create situs inversus).
  - Note: the gallery shows the raw canonical array, not the radiological display.
- Calibration: ECE ⟨PENDING⟩. A sigmoid score is not a probability by default (Guo et al. 2017).

## 10 Limitations (0:40)
- 27 training patients; a single 9-patient validation split with a wide CI.
- Domain shift to NSCLC (tumours, atelectasis); possibly a different contour convention (Q5).
- Validation Dice is optimistic (selection on the same 9 patients); the internal test is the honest number.
- Axis directions from validated anatomy (no header codes); voxel correspondence from `ct.npy` equality. `LUNG1-007`
  has no `ct.npy` (predicted from NIfTI, flagged; question to the instructor).
- Resolution ceiling ≈ 0.988 at 2 mm in-plane; MPS non-determinism; retraining ablations not run; no clinical
  validation.

## 11 Improvement & software design (0:30)
- **Improvement:** beat the resolution ceiling with 1.5 mm in-plane spacing or **soft (un-thresholded, linearly
  resampled) training targets** that teach partial-volume boundaries; then a 5-fold cross-validated ensemble over all
  36 development patients.
- **Software:**
  - `src/` package with 14 modules and one central notebook that only calls functions; 101 tests, all passing.
  - Gates G0–G8, an append-only decision log, and the internal-test guard with its access log.
  - Approval-gated hidden-test export.
