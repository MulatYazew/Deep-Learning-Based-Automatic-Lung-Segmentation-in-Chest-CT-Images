# Automatic lung segmentation in chest CT with a 3D U-Net

![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB)
![PyTorch MPS](https://img.shields.io/badge/PyTorch-Apple%20MPS-EE4C2C)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)
![Licence](https://img.shields.io/badge/licence-Apache%202.0-blue)

Exam project for *AI for Experimental and Applied Physics*, University of Pavia (laboratory supervisor I. Postuma).
A residual 3D U-Net is trained from random initialisation on the LCTSC data set to segment both lungs. It writes a
binary `lung_mask.npy` for each of ten hidden test CTs, on exactly the grid on which they were delivered.

![Validation cases: reference green, prediction purple, false positives orange, false negatives blue](figures/07_validation/validation_best_median_worst.png)

> A high Dice on this data set is not clinical validation.

## Results at a glance

| Quantity | Value | Source |
|---|---|---|
| Internal test Dice, 24 patients, mean [95 % CI] | not computed yet | `results/tables/internal_test_summary.csv` |
| Validation Dice, 9 patients (optimistic), mean | not computed yet | `results/tables/validation_summary_full.csv` |
| Resolution ceiling (perfect mask through the 2 × 2 × 3 mm grid), mean round-trip Dice | 0.9879 | `results/tables/g4_roundtrip_label_interp_comparison.csv` |
| Hidden test | 10 masks on the delivered grids; no labels, so no Dice | `results/submission/` |

## Pipeline

```mermaid
flowchart LR
  A[LCTSC DICOM<br/>CT + RTSTRUCT] --> B[Reconstruction<br/>affine, rasterisation]
  B --> C[Quality checks<br/>G0–G3]
  C --> D[preprocess_ct<br/>clip, crop, resample,<br/>window, pad]
  D --> E[Residual 3D U-Net<br/>27 train / 9 val]
  E --> F[Selection on validation<br/>threshold, post-processing]
  F --> G[Frozen recipe]
  G --> H[Internal test<br/>24 patients, once]
  G --> I[Hidden test<br/>10 CTs]
  I --> J[restore_to_grid<br/>delivered grid]
  J --> K[Submission + check G8]
```

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt          # exact environment of the results
export PYTORCH_ENABLE_MPS_FALLBACK=0
.venv/bin/python -m pytest                               # unit tests
.venv/bin/papermill notebooks/lung_segmentation_3d_unet.ipynb work/logs/smoke.ipynb -p MODE smoke
```

The data are not in the repository. LCTSC and the hidden test go to `dataset/` as described in
`notebooks/lung_segmentation_3d_unet.ipynb` (chapter 1). A smoke run takes a few minutes on five training patients
and writes its figures to `work/smoke/figures/`. The full run (`-p MODE full`) trains for about 7 h on an Apple M4.

## Repository map

| Path | Content |
|---|---|
| `notebooks/lung_segmentation_3d_unet.ipynb` | The only notebook: the executable record in ten chapters |
| `src/` | Package: DICOM and RTSTRUCT reading, geometry, preprocessing, augmentation, model, training, evaluation, inference, figures |
| `config/config.py` | Every parameter, in one immutable configuration |
| `tests/` | Unit tests, including geometry, preprocessing round trip, metrics, the submission contract and equivalence with the training-time code |
| `docs/` | Assignment, methods and deviations, decision log, AI use, internal-test provenance |
| `figures/01_data … 09_hidden_test/` | Figures of the full run, by pipeline stage |
| `results/tables/` | Every number in the text, as CSV or JSON |
| `results/quality_checks/` | One CSV per quality check G0–G8 |
| `results/decision_log.csv` | Every design decision and approval |
| `results/submission/` | The deliverable (not in git: patient data) |
| `work/` | Caches, checkpoints, logs, smoke outputs (not in git) |

## Method

**Data.** LCTSC (Yang et al., 2017; 2018) has 60 planning CTs from three sites with expert lung contours. The 36
`LCTSC-Train-*` patients are split by patient into 27 for training and 9 for validation, three per site. The 24
`LCTSC-Test-*` patients form the internal test set. The hidden test is ten NSCLC-Radiomics CTs (Aerts et al., 2014),
a lung-cancer cohort and therefore a domain shift.

**Geometry.** Each CT is rebuilt from DICOM with an explicit index-to-patient affine. Contours are rasterised through
its inverse. The hidden arrays are never re-indexed. For nine cases the delivered `ct.npy` was proven equal to the
NIfTI array under the identity transform alone. The axis directions, missing from the headers, were inferred from
anatomical rules that had been validated on the 60 LCTSC CTs.

**Preprocessing.** One function, used everywhere: clip to [−1024, 1000] HU, crop to the body plus 10 mm, resample to
about 2 × 2 × 3 mm, window [−1000, 400] HU, pad to a multiple of 16. Its geometry is recorded and inverted exactly. A
perfect mask taken through this grid and back keeps a Dice of 0.988 on average: the resolution ceiling.

**Model and training.** A four-level residual 3D U-Net (Çiçek et al., 2016) with instance normalisation and
1.4 million parameters. Training: 32 epochs × 200 iterations on 128 × 128 × 64 patches; loss 0.5 (1 − soft Dice) +
0.5 BCE; AdamW with warm-up and cosine decay. Augmentation is physical only: small rotations, scaling, noise, blur,
contrast and offset, with no left–right mirroring. Patch, batch and width were chosen from a measured MPS benchmark.

**Selection and evaluation.** Checkpoint, threshold and post-processing were chosen on validation only, with a
post-processing rule fixed in advance. The recipe was then frozen and the internal test evaluated once. Metrics:
per-patient Dice on the original grid, HD95 and ASSD in millimetres (Taha and Hanbury, 2015), and a reliability
diagram (Guo et al., 2017).

**Quality checks.** Nine checks (G0–G8) cover the data audit, reconstruction, rasterisation, orientation,
preprocessing, split, model budget, internal test and submission. Each writes a CSV and stops the pipeline on a
critical failure.

## Hidden-test delivery

`results/submission/hidden_test_dataset/LUNG1-xxx/` holds byte copies of the delivered `ct.npy` and `pixdim.npy`,
plus `lung_mask.npy` (`uint8`, values {0, 1}, shape equal to `ct.npy`). `LUNG1-007` was delivered without a
`ct.npy`. Its mask was predicted from `CT.nii.gz`, and its folder holds `pixdim.npy`, `lung_mask.npy` and a
`NOTE.txt`. The submission check (`results/submission/submission_audit.csv`) reloads every mask and compares it with
the original source. `results/submission/hidden_test_masks.zip` contains the masks and the note only.

## Limitations

- **Small data.** There are 27 training patients and one 9-patient validation split.
- **Domain shift** to a lung-cancer cohort.
- **Training targets** were resampled by linear interpolation plus threshold instead of nearest neighbour. This is
  documented and measured in `docs/methods.md`.
- **Hidden-test orientation.** The axis directions rest on anatomy. The voxel correspondence of `LUNG1-007` is
  unverified.
- **Disjointness** from LCTSC is shown for identical scans only.
- **Internal test.** Its images and labels were read for quality checks before freezing
  (`docs/internal_test_provenance.md`).
- **No clinical validation.**

## Reproducibility

- **Environment.** `requirements-lock.txt` pins the exact environment, and `results/environment.json` records the
  machine.
- **Training-time code.** The code was cleaned after training started. `tests/test_equivalence.py` shows that the
  current code reproduces the training-time code on the same inputs.
- **Determinism.** Seeds are fixed, but MPS kernels are not bit-deterministic.

## References

See `docs/methods.md`: Aerts et al. (2014); Çiçek et al. (2016); Guo et al. (2017); Okabe and Ito (2008); Taha and
Hanbury (2015); Yang et al. (2017, 2018); course lectures L01 and L08–L11.

## AI use

This project was developed with an AI coding assistant. What it did and what the author decided is stated in
[`docs/AI_USE.md`](docs/AI_USE.md).

## Licence and acknowledgements

Code under the Apache License 2.0 (`LICENSE`). Data are not redistributed and remain under their TCIA licences. The
author thanks I. Postuma for the course and the data. The data were provided by The Cancer Imaging Archive, the
AAPM 2017 Thoracic Auto-segmentation Challenge organisers and the NSCLC-Radiomics contributors.
