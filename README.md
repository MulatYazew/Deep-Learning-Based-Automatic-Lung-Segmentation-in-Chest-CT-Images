# Automatic lung segmentation in chest CT with a 3D U-Net

![Python 3.14](https://img.shields.io/badge/python-3.14-3776AB)
![PyTorch MPS](https://img.shields.io/badge/PyTorch-Apple%20MPS-EE4C2C)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)
![Licence](https://img.shields.io/badge/licence-Apache%202.0-blue)

Exam project for *AI for Experimental and Applied Physics*, University of Pavia (laboratory supervisor I. Postuma).
A residual 3D U-Net is trained from random initialisation on the LCTSC data set to segment both lungs. It writes a
binary `lung_mask.npy` for each of ten hidden test CTs, on exactly the grid on which they were delivered.

> A high Dice on this data set is not clinical validation.

## Results at a glance

| Quantity | Value | Source |
|---|---|---|
| Validation Dice, 24 `LCTSC-Test-*` patients, mean [95 % CI] (optimistic: also used for selection) | not computed yet | `results/tables/validation_summary_full.csv` |
| Grid-conversion round trip (measured): Dice of a reference mask taken to the 2 × 2 × 3 mm grid with nearest neighbour and back; what the conversion loses, not an upper bound on the model | 0.9866 | `results/tables/g4_roundtrip_label_interp_comparison.csv` |
| Hidden test (10 NSCLC-Radiomics CTs) | masks on the delivered grids; scored by the evaluator | `results/submission/` |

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
  J --> K[Submission check]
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
and writes its figures to `work/smoke/figures/`. The full run (`-p MODE full`) trains within a planned 6 h budget on an Apple M4;
measured training time: not computed (`results/tables/training_time_full.json`).

## Repository map

| Path | Content |
|---|---|
| `notebooks/lung_segmentation_3d_unet.ipynb` | The only notebook: the executable record in ten chapters |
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
perfect mask taken through this grid and back keeps a Dice of 0.987 on average (the measured grid-conversion round
trip); this is what the conversion loses, not an upper bound on the model.

**Model and training.** A four-level residual 3D U-Net (Çiçek et al., 2016) with instance normalisation, trained
from random initialisation: 200 iterations per epoch for the number of epochs the training plan fits into the 6 h
budget; loss 0.5 (1 − soft Dice) + 0.5 BCE; AdamW with warm-up and cosine decay. Patch, batch and width are chosen by
a rule fixed in advance from a measured MPS benchmark (`results/tables/selected_config_full.json`). Augmentation is
physical only: small rotations, scaling, noise, blur, contrast and offset, with no left–right mirroring.

**Selection and evaluation.** Checkpoint, threshold and post-processing are chosen on the validation set only, with
a post-processing rule fixed in advance; the recipe is then frozen before any hidden-test inference. Because the
validation patients make these choices, the validation Dice is optimistic. Metrics:
per-patient Dice on the original grid, HD95 and ASSD in millimetres (Taha and Hanbury, 2015), and a reliability
diagram (Guo et al., 2017).

**Quality checks.** Nine quality checks cover the data audit, reconstruction, rasterisation, orientation,
preprocessing, split, training budget, frozen recipe and submission. Each writes a CSV and stops the pipeline on a
critical failure. The run is fully automatic: no stage waits for a manual approval. Before hidden-test inference,
the frozen recipe is validated against criteria fixed in advance: best validation checkpoint, the patch and width it
was trained with, the pre-registered threshold and post-processing rule, source code unchanged since freezing, the
checkpoint trained by this same code with nearest-neighbour targets. Non-blocking findings, such as a training time
above budget, are reported as warnings.

## Hidden-test delivery

The pipeline writes `results/submission/hidden_test_dataset/LUNG1-xxx/` with byte copies of the delivered `ct.npy`
and `pixdim.npy` plus `lung_mask.npy` (`uint8`, values {0, 1}, shape equal to `ct.npy`). `LUNG1-007` is delivered
without a `ct.npy`, so its mask is predicted from `CT.nii.gz`, and its folder holds `pixdim.npy`, `lung_mask.npy`
and a `NOTE.txt`. The submission check (`results/submission/submission_audit.csv`) reloads every mask and compares it
with the original source; `results/submission/hidden_test_masks.zip` contains the masks and the note only. Status:
not run yet.

## Limitations

- **Small data.** 36 training patients and 24 validation patients.
- **Optimistic validation.** The validation patients also select checkpoint, threshold and post-processing; no
  labelled patient is held out beyond them. The unbiased score is the evaluator's Dice on the hidden test.
- **Domain shift** to a lung-cancer cohort.
- **Hidden-test orientation.** The axis directions rest on anatomy. The voxel correspondence of `LUNG1-007` is
  unverified.
- **Disjointness** from LCTSC is shown for identical scans only.
- **No clinical validation.**

## Reproducibility

- **Environment.** `requirements-lock.txt` pins the exact environment, and `results/environment.json` records the
  machine.
- **Code provenance.** Every checkpoint stores the hashes of the source files that trained it; the recipe
  validation refuses a checkpoint trained by other code.
- **Determinism.** Seeds are fixed, but MPS kernels are not bit-deterministic.

## References

See `docs/methods.md`: Aerts et al. (2014); Çiçek et al. (2016); Guo et al. (2017); Okabe and Ito (2008); Taha and
Hanbury (2015); Yang et al. (2017, 2018); course lectures L01 and L08–L11.

**Use of AI tools.** An AI coding assistant was used in this project; see [`docs/AI_USE.md`](docs/AI_USE.md).

## Licence and acknowledgements

Code under the Apache License 2.0 (`LICENSE`). Data are not redistributed and remain under their TCIA licences. The
author thanks I. Postuma for the course and the data. The data were provided by The Cancer Imaging Archive, the
AAPM 2017 Thoracic Auto-segmentation Challenge organisers and the NSCLC-Radiomics contributors.
