# Automatic lung segmentation in chest CT with a 3D U-Net

![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB)
![PyTorch MPS](https://img.shields.io/badge/PyTorch-Apple%20MPS-EE4C2C)
![Tests](https://img.shields.io/badge/tests-121%20passed-0A9EDC)
![Licence](https://img.shields.io/badge/licence-Apache%202.0-blue)

Semester project for *Physical Sensors and Systems for Biomedical Imaging*, Artificial Intelligence for Science and
Technology, a joint programme of the University of Milano-Bicocca and the University of Pavia (laboratory supervisor
I. Postuma). Author: Mulat Yazew Chekol.
A residual 3D U-Net is trained from random initialisation on the LCTSC data set to segment both lungs. It writes a
binary `lung_mask.npy` for each of ten hidden test CTs, on exactly the grid on which they were delivered.

> A high Dice on this data set is not clinical validation.

![Validation cases: worst, median and best](figures/07_validation/validation_best_median_worst.png)

*Worst, median and best of the 24 validation patients (reference green, prediction purple, false positive orange,
false negative blue).*

## Results at a glance

Validation on the 24 `LCTSC-Test-*` patients, per patient on the original CT grid. **These numbers are optimistic**:
the same patients chose the checkpoint, the threshold and the post-processing. The unbiased score is the
evaluator's Dice on the hidden test, which is not available to the author.

| Quantity | Value | Source |
|---|---|---|
| Dice, mean ± SD | **0.9745 ± 0.0160** | `results/tables/validation_summary_full.csv` |
| Dice, bootstrap 95 % CI of the mean | [0.9678, 0.9803] | same |
| Dice, median [IQR] | 0.9755 [0.9714, 0.9868] | same |
| Dice, min / max | 0.9253 (S2-204) / 0.9916 (S3-202) | `results/tables/validation_per_patient_full.csv` |
| Dice by site, mean (min) | S1 0.9869 (0.9827) · S2 0.9605 (0.9253) · S3 0.9760 (0.9556) | same |
| HD95, median [IQR] (mean) | 2.50 mm [0.98, 4.29] (8.07 mm, one outlier at 132 mm) | `results/tables/validation_summary_full.csv` |
| ASSD, median | 0.68 mm | same |
| Sensitivity / precision, mean | 0.976 / 0.973 | same |
| Dice with the frozen recipe (threshold 0.5 + `size_filter`), mean (min) | 0.9748 (0.9279) | `results/tables/ablation_threshold_post_full.csv` |
| Threshold / post-processing (pre-registered rule) | 0.5 / `size_filter` | `results/frozen_recipe.json` |
| Calibration, expected calibration error | 0.0012 | `results/tables/postproc_selection_full.json` |
| Checkpoint | epoch 31 of 0–42 (iteration 6 400), best mean validation Dice | `results/frozen_recipe.json` |
| Measured training time | 5.00 h (3.74 h iterations + 1.26 h validation), 43 epochs × 200 iterations | `results/tables/training_time_full.json` |
| Grid-conversion round trip (measured): Dice of a reference mask taken to the 2 × 2 × 3 mm grid with nearest neighbour and back, 36 training patients; what the conversion loses, not an upper bound on the model | 0.9866 (min 0.9820) | `results/tables/g4_roundtrip_full.csv` |
| Hidden test (10 NSCLC-Radiomics CTs) | 10/10 masks pass the submission check; scored by the evaluator | `results/submission/submission_audit.csv` |

The first rows describe the model output at threshold 0.5 without post-processing (section 9.1). The frozen
recipe adds `size_filter`, which raises the mean by 0.0003.

## Pipeline

```mermaid
flowchart LR
  A[LCTSC DICOM<br/>CT + RTSTRUCT] --> B[Reconstruction<br/>affine, rasterisation]
  B --> C[Quality checks<br/>data, geometry, orientation]
  C --> D[preprocess_ct<br/>clip, crop, resample,<br/>window, pad]
  D --> E[Residual 3D U-Net<br/>36 train / 24 val]
  E --> F[Selection on validation<br/>checkpoint, threshold, post-processing]
  F --> G[Frozen and validated recipe]
  G --> I[Hidden test<br/>10 CTs]
  I --> J[restore_to_grid<br/>delivered grid]
  J --> K[Submission check<br/>10/10 PASS]
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt          # exact environment of the results
export PYTORCH_ENABLE_MPS_FALLBACK=0
.venv/bin/python -m pytest                               # unit tests (121)
```

Then open `notebooks/lung_segmentation_3d_unet.ipynb` with the `.venv` kernel, set `MODE` in the first code cell and
choose **Run All**. The data are not in the repository. LCTSC and the hidden test go to `dataset/` as described in
section 1 of the notebook. `MODE = "smoke"` runs every stage on five training patients in a few minutes and writes
its figures to `work/smoke/figures/`. `MODE = "full"` is the reported run. Its training took 5.00 h on an Apple M4
(MPS), within the planned 6 h budget (plan: 5.89 h).

## Repository map

| Path | Content |
|---|---|
| `notebooks/lung_segmentation_3d_unet.ipynb` | The only notebook: the executable record, in ten numbered parts |
| `src/` | Package: DICOM and RTSTRUCT reading, geometry, preprocessing, augmentation, model, training, evaluation, inference, figures |
| `config/config.py` | Every parameter, in one immutable configuration |
| `tests/` | Unit tests: geometry, preprocessing round trip, split, metrics, training resume guard, recipe validation and the submission contract |
| `docs/` | Assignment, methods, decision log |
| `figures/01_data … 09_hidden_test/` | Figures of the full run, by pipeline stage (`09_hidden_test/` stays local: hidden CTs) |
| `results/tables/` | Every number in the text, as CSV or JSON |
| `results/quality_checks/` | One CSV per quality check, named after it |
| `results/decision_log.csv` | Every design decision, with evidence and justification |
| `results/submission/` | The deliverable (not in git: patient data) |
| `work/` | Caches, checkpoints, logs, smoke outputs (not in git) |

## Method

**Data.** LCTSC (Yang et al., 2017; 2018) has 60 planning CTs from three sites with expert lung contours. The split
follows the challenge's designated partitions, by patient: the 36 `LCTSC-Train-*` patients are the training set and
the 24 `LCTSC-Test-*` patients (eight per site) the validation set. The test set is ten hidden NSCLC-Radiomics CTs
(Aerts et al., 2014), a lung-cancer cohort and therefore a domain shift.

**Geometry.** Each CT is rebuilt from DICOM with an explicit index-to-patient affine. Contours are rasterised through
its inverse. The hidden arrays are never re-indexed. For nine cases the delivered `ct.npy` was proven equal to the
NIfTI array under the identity transform alone. The axis directions, missing from the headers, were inferred from
anatomical rules that had been validated on the 60 LCTSC CTs.

**Preprocessing.** One function, used everywhere: clip to [−1024, 1000] HU, crop to the body plus 10 mm, resample to
about 2 × 2 × 3 mm, window [−1000, 400] HU, pad to a multiple of 16. Its geometry is recorded and inverted exactly.
Training targets are resampled with nearest neighbour, as the assignment prescribes for categorical masks. A
perfect mask taken through this grid and back keeps a Dice of 0.9866 on average (the measured grid-conversion
round trip); this is what the conversion loses, not an upper bound on the model.

**Model and training.** A four-level residual 3D U-Net (Çiçek et al., 2016) with base width 16 and instance
normalisation, trained from random initialisation on patches of 96 × 96 × 48 voxels, batch 2 (peak MPS memory
2.6 GB). Patch, batch and width were chosen by a rule fixed in advance from a measured MPS benchmark
(`results/tables/selected_config_full.json`); the training plan then fitted 43 epochs of 200 iterations into the
6 h budget. Loss 0.5 (1 − soft Dice) + 0.5 BCE; AdamW with warm-up and cosine decay; validation every second epoch.
Augmentation is physical only: small rotations, scaling, noise, blur, contrast and offset, with no left–right
mirroring. The learning curves are in `figures/06_training/learning_curves.png`: the mean validation Dice reaches
0.960 at 1 200 iterations and stays between 0.965 and 0.975 from 1 600 iterations on.

**Selection and evaluation.** Checkpoint, threshold and post-processing are chosen on the validation set only, by
rules written down before the post-processed scores existed; the recipe is then frozen before any hidden-test
inference. Threshold: 0.5 unless another value gains more than 0.002 mean Dice (none did). Post-processing: the
best of `none`, `keep_2` and `size_filter` (remove components below 1 % of the predicted volume), with `size_filter`
preferred when `keep_2` is less than 0.002 better, because `keep_2` could delete a lung split in two by a tumour.
`keep_2` scored 0.9764 and `size_filter` 0.9748, a difference of 0.0016, so `size_filter` was chosen. Metrics:
per-patient Dice on the original grid, HD95 and ASSD in millimetres (Taha and Hanbury, 2015), and a reliability
diagram (Guo et al., 2017).

**Quality checks.** Nine quality checks cover the data audit, reconstruction, rasterisation, orientation,
preprocessing, split, training budget, frozen recipe and submission. Each writes a CSV and stops the pipeline on a
critical failure; in the reported run every critical check passed. The run is fully automatic: no stage waits for a
manual approval. Before hidden-test inference, the frozen recipe is validated against criteria fixed in advance
(`results/tables/recipe_validation_full.json`, 8/8 passed): best validation checkpoint, the patch and width it was
trained with, the pre-registered threshold and post-processing rule, source code unchanged since freezing, the
checkpoint trained by this same code with nearest-neighbour targets.

## What worked and what did not

- **Site S1** is segmented almost at the level of the grid conversion (mean Dice 0.9869, HD95 ≤ 2 mm for all eight
  patients).
- **Site S2** is the hardest (mean 0.9605). Its worst patient, `LCTSC-Test-S2-204` (Dice 0.9253, HD95 132 mm), has a
  false-positive region outside the body at the edge of the field of view, plus missed lung at the bases. The
  region is larger than 1 % of the predicted volume, so `size_filter` keeps it (0.9279); `keep_2` would have removed
  it (0.9662) but lost by the pre-registered rule on the mean. The rule was not changed afterwards.
- **Errors at the hilum and the lung bases** are the most common residual errors in the median case.

## Hidden-test delivery

`results/submission/hidden_test_dataset/LUNG1-xxx/` holds byte copies of the delivered `ct.npy` and `pixdim.npy`
plus `lung_mask.npy` (`uint8`, values {0, 1}, shape equal to `ct.npy`). `LUNG1-007` is delivered without a `ct.npy`,
so its mask is predicted from `CT.nii.gz`, and its folder holds `pixdim.npy`, `lung_mask.npy` and a `NOTE.txt`. The
submission check (`results/submission/submission_audit.csv`) reloads every mask and compares it with its source: all
10 cases pass, none is empty, and both hidden-test releases are unchanged (hash comparison). Re-predicting
`LUNG1-001` and `LUNG1-007` reproduces the submitted masks bit for bit. The predicted lung volumes range from 2.6 to
6.4 L, with one or two connected components (the two lungs) per case. No Dice is computed on the hidden test: there
are no labels. `results/submission/hidden_test_masks.zip` contains the ten masks and the note only.

## Limitations

- **Small data.** 36 training patients and 24 validation patients.
- **Optimistic validation.** The validation patients also select checkpoint, threshold and post-processing; no
  labelled patient is held out beyond them. The unbiased score is the evaluator's Dice on the hidden test.
- **Domain shift** to a lung-cancer cohort; S2-204 shows that a false positive outside the body can survive
  `size_filter`.
- **Hidden-test orientation.** The axis directions rest on anatomy. The voxel correspondence of `LUNG1-007` is
  unverified, because no `ct.npy` was delivered for it.
- **Disjointness** from LCTSC is shown for identical scans only.
- **No clinical validation.**

## Reproducibility

- **Environment.** `requirements-lock.txt` pins the exact environment, and `results/environment.json` records the
  machine.
- **Code provenance.** Every checkpoint stores the hashes of the source files that trained it; the recipe
  validation refuses a checkpoint trained by other code.
- **Run record.** `results/run_status/20261217-123326_full_p7.csv` lists every section of the reported run. The
  frozen-recipe check first failed there, because the test suite found an interrupted earlier smoke run; after a
  fresh smoke run, sections 9.3 and 9.4 were executed again in the same kernel and passed. Both attempts are in the
  record.
- **Determinism.** Seeds are fixed, but MPS kernels are not bit-deterministic.

## References

See `docs/methods.md`: Aerts et al. (2014); Çiçek et al. (2016); Guo et al. (2017); Okabe and Ito (2008); Taha and
Hanbury (2015); Yang et al. (2017, 2018); course lectures L01 and L08–L11.

## Licence and acknowledgements

Code under the Apache License 2.0 (`LICENSE`). Data are not redistributed and remain under their TCIA licences. The
author thanks I. Postuma for the course and the data. The data were provided by The Cancer Imaging Archive, the
AAPM 2017 Thoracic Auto-segmentation Challenge organisers and the NSCLC-Radiomics contributors.
