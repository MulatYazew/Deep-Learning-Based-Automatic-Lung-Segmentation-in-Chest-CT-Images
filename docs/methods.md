# Methods, deviations and open questions

This note complements the notebook (`notebooks/lung_segmentation_3d_unet.ipynb`). The notebook shows how each
result was produced. This note states what the results mean, where the work departs from the assignment, and what
remains uncertain. Every number below comes from a file in `results/tables/`, named next to it.

## 1 Data and task

LCTSC (Yang et al., 2017; 2018) provides 60 thoracic planning CTs from three institutions with expert lung contours.
The 36 `LCTSC-Train-*` patients are the development set: 27 for training and 9 for validation, stratified by site.
The 24 `LCTSC-Test-*` patients are the internal test set. The task is the union of the left and right lung.

The hidden test set is ten CTs from NSCLC-Radiomics (Aerts et al., 2014), a lung-cancer cohort. Large tumours,
collapsed lung and effusions are common there, which is a domain shift from LCTSC. Its reference contours may also
follow a different convention for tumour and central airways.

## 2 Pipeline in brief

- **Geometry.** CTs are rebuilt from DICOM with an explicit index-to-patient affine. Contours are rasterised through
  its inverse.
- **Preprocessing.** One input-only function: clip to [−1024, 1000] HU, crop to the body plus 10 mm, resample to
  about 2 × 2 × 3 mm, window [−1000, 400] HU to [0, 1], pad to a multiple of 16. The function records its geometry and
  inverts it exactly.
- **Model.** A residual 3D U-Net (Çiçek et al., 2016) with 1 423 841 parameters, trained from random initialisation
  for 32 epochs of 200 iterations: patches of 128 × 128 × 64 voxels, batch 2, AdamW with cosine decay, loss
  0.5 (1 − soft Dice) + 0.5 BCE.
- **Inference.** Sliding window with Gaussian weighting. The soft score is interpolated back to the original grid,
  then thresholded and post-processed.
- **Evaluation.** Hard Dice per patient on the original grid, averaged over patients. HD95 and ASSD in millimetres
  follow Taha and Hanbury (2015).

## 3 Deviation: how the training targets were resampled

The assignment says that an already categorical mask should be transformed with nearest-neighbour interpolation.
The checkpoint was instead trained on targets made by linear interpolation of the 0/1 mask, thresholded at 0.5. The
targets are still binary; the difference is how boundary voxels are assigned. The deviation was noticed after
training had started and kept by the author's decision, because retraining (about 7 h) did not fit the deadline.

Its size was measured on the 36 development patients
(`g4_roundtrip_label_interp_comparison.csv`). Each reference mask was taken to the model grid with each method,
restored to the original grid, and compared with the original.

| Target method | Round-trip Dice, mean | Round-trip Dice, min | Max centroid shift |
|---|---|---|---|
| linear + threshold (used) | 0.9879 | 0.9845 | 0.53 mm |
| nearest neighbour (assignment) | 0.9866 | 0.9820 | 0.58 mm |

The two target sets agree with a Dice of 0.9963 on average (minimum 0.9920). The centroid shifts stay below
0.6 mm, under a third of a 2 mm voxel, so neither method moves the lung. The used method reproduces the boundary
slightly better. The deviation is therefore small and, if anything, favourable, but it remains a deviation. A model
trained on nearest-neighbour targets was not run. The output masks follow the rule: they are thresholded on the
delivered grid and never resampled as labels.

## 4 What the evaluation numbers mean

- **Validation (9 patients) is optimistic.** The same patients chose the checkpoint (the best of 16 validations),
  the threshold and the post-processing. Validation mean Dice: not computed yet (`validation_summary_full.csv`).
- **The internal test (24 patients) is the headline.** It was evaluated once, after the recipe was frozen and
  approved. Its images and labels were read earlier for quality checks, never for training or selection
  (`docs/internal_test_provenance.md`), so it is called "evaluated once after freezing", not "untouched". Mean Dice
  [95 % bootstrap CI]: not computed yet (`internal_test_summary.csv`).
- **The resolution ceiling is a measured experiment, not an upper bound.** The round trip in section 3 shows how
  much a perfect mask loses through the 2 mm grid: about 0.012 in Dice. This is an experiment on reference masks.
  A network does not have to stay below it, because it predicts soft scores that are interpolated before the
  threshold. A model Dice close to 0.988 nevertheless indicates that resolution, not the network, limits the result.
- **There is no hidden-test Dice.** No labels were provided. Only volumes, component counts and visual checks are
  reported.

## 5 Geometry of the hidden test

Four questions were treated separately (`results/orientation_decision.md`, `results/quality_checks/gate_G3_full.csv`).

1. **Correspondence.** For the nine cases with both releases, `ct.npy` equals the NIfTI array under the identity
   transform only, among all 48 axis permutations and flips, with zero differing voxels. `pixdim.npy` equals the
   NIfTI voxel sizes. The array that is predicted on is therefore the delivered array.
2. **Directions.** The headers carry no orientation (`qform_code = sform_code = 0`), so the directions (`LAS`) come
   from four anatomical rules. The rules were validated on the 60 LCTSC CTs, whose orientation is known. For the
   left–right axis, the probability that the 10-case majority is wrong is P(X ≥ 6) = 5.2 × 10⁻⁵ at the estimated
   rule error, and 2.5 × 10⁻³ at its one-sided 95 % Clopper–Pearson bound. This assumes independent errors. The
   bound exceeds the 10⁻³ criterion and the author accepted the residual risk. A wrong direction could affect what
   the network sees, never where the mask is written: masks are produced in the delivered index order.
3. **`LUNG1-007`** has no `ct.npy`. It was predicted from the NIfTI array as loaded. Shape, voxel sizes, header
   codes and hashes are recorded, and a `NOTE.txt` accompanies the mask. Its correspondence with an `.npy` array
   cannot be verified and is not claimed.
4. **Intensity.** Every hidden CT has a spike of voxels at exactly 1000 HU and nothing above. The release was
   clipped to [−1024, 1000] HU, and the training inputs are clipped identically.

## 6 Post-processing and calibration

The post-processing rule was fixed before any post-processed validation Dice existed:
- **Candidates.** `none`; `keep2`, which keeps the two largest 26-connected components holding at least 1 % of the
  predicted volume; and `size_filter`, which removes components smaller than 1 % of that volume.
- **Choice.** The best mean validation Dice wins, with `size_filter` preferred when it is within 0.002 of `keep2`.
- **Threshold.** It stays at 0.5 unless another value gains more than 0.002.

Calibration is assessed with a reliability diagram (Guo et al., 2017). That work concerns classifiers, so here it
is a check: voxel scores are neither independent nor necessarily probabilities. Selected rule and expected
calibration error: not computed yet (`postproc_selection_full.json`).

## 7 Reproducibility

Code was reorganised after training started. `results/tables/equivalence_reference_full.csv` shows that the
current code reproduces the training-time code (`work/reference_code/`). It compares architecture, configuration,
preprocessing, targets, inverse mapping, and the end-to-end scores and Dice on validation patients. Measured
training time: about 706 s of iterations per epoch plus 60 s of validation every second epoch. The total exceeded
the 6 h budget (`training_time_full.json`). MPS kernels are not bit-deterministic.

## 8 Open questions

- The axis directions of the hidden arrays, confirmed by anatomy only.
- Whether any hidden patient is also an LCTSC patient. LCTSC does not name its institutions, but A. Dekker, a
  co-author of its data citation, is listed with a MAASTRO affiliation as a provider of NSCLC-Radiomics. The
  duplicate search rules out identical scans only.
- The missing `LUNG1-007/ct.npy`.
- Whether the target-resampling deviation is acceptable.
- Whether the internal test, read during quality checks, is accepted as the test estimate.

These questions are in the draft email to the instructor (`results/presentation/email_to_instructor_DRAFT.md`).

## References

- Aerts, H. J. W. L. et al. (2014). Decoding tumour phenotype by noninvasive imaging using a quantitative radiomics
  approach. *Nature Communications*. doi:10.1038/ncomms5006. Data: NSCLC-Radiomics, The Cancer Imaging Archive,
  doi:10.7937/K9/TCIA.2015.PF0M9REI.
- Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T. and Ronneberger, O. (2016). 3D U-Net: learning dense
  volumetric segmentation from sparse annotation. arXiv:1606.06650 (MICCAI 2016).
- Guo, C., Pleiss, G., Sun, Y. and Weinberger, K. Q. (2017). On calibration of modern neural networks. *Proceedings
  of the 34th International Conference on Machine Learning*, PMLR 70, 1321–1330.
- Okabe, M. and Ito, K. (2002, revised 2008). Color Universal Design: how to make figures and presentations that are
  friendly to colorblind people. https://jfly.uni-koeln.de/color/ (palette of all figures).
- Taha, A. A. and Hanbury, A. (2015). Metrics for evaluating 3D medical image segmentation: analysis, selection, and
  tool. *BMC Medical Imaging* 15:29. doi:10.1186/s12880-015-0068-x.
- Yang, J. et al. (2017). Data from Lung CT Segmentation Challenge (LCTSC), version 3. The Cancer Imaging Archive.
  doi:10.7937/K9/TCIA.2017.3R3FVZ08.
- Yang, J. et al. (2018). Autosegmentation for thoracic radiation treatment planning: a grand challenge at AAPM 2017.
  *Medical Physics*. doi:10.1002/mp.13141.
- Course lectures L01, L08–L11 (`docs/course/`), University of Pavia.
