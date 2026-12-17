# Methods and open questions

This note complements the notebook (`notebooks/lung_segmentation_3d_unet.ipynb`). The notebook shows how each
result was produced. This note states what the results mean and what remains uncertain. Every number below comes from a file in `results/tables/`, named next to it.

## 1 Data and task

LCTSC (Yang et al., 2017; 2018) provides 60 thoracic planning CTs from three institutions with expert lung contours.
The split follows the challenge's designated partitions, by patient: the 36 `LCTSC-Train-*` patients are the training
set and the 24 `LCTSC-Test-*` patients (eight per site) the validation set. The hidden release is the test set. The
task is the union of the left and right lung.

The hidden test set is ten CTs from NSCLC-Radiomics (Aerts et al., 2014), a lung-cancer cohort. Large tumours,
collapsed lung and effusions are common there, which is a domain shift from LCTSC. Its reference contours may also
follow a different convention for tumour and central airways.

## 2 Pipeline in brief

- **Geometry.** CTs are rebuilt from DICOM with an explicit index-to-patient affine. Contours are rasterised through
  its inverse.
- **Preprocessing.** One input-only function: clip to [−1024, 1000] HU, crop to the body plus 10 mm, resample to
  about 2 × 2 × 3 mm, window [−1000, 400] HU to [0, 1], pad to a multiple of 16. The function records its geometry and
  inverts it exactly.
- **Targets.** The reference masks are resampled to the model grid with nearest neighbour, as the assignment
  prescribes for categorical masks.
- **Model.** A residual 3D U-Net (Çiçek et al., 2016), trained from random initialisation with 200 iterations per
  epoch, AdamW with warm-up and cosine decay, loss 0.5 (1 − soft Dice) + 0.5 BCE. Patch, batch and width come from
  a measured MPS benchmark and a selection rule fixed in advance (`selected_config_full.json`); the number of
  epochs from the training plan for the 6 h budget (`training_plan_full.json`).
- **Inference.** Sliding window with Gaussian weighting. The soft score is interpolated back to the original grid,
  then thresholded and post-processed.
- **Evaluation.** Hard Dice per patient on the original grid, averaged over patients. HD95 and ASSD in millimetres
  follow Taha and Hanbury (2015).

## 3 Training targets and the resolution ceiling

The assignment says that an already categorical mask is transformed with nearest-neighbour interpolation, and the
training targets follow it. For comparison, the round trip of every training mask through the model grid was also
measured with linear interpolation of the 0/1 mask followed by a 0.5 threshold
(`g4_roundtrip_label_interp_comparison.csv`, 36 training patients):

| Target method | Round-trip Dice, mean | Round-trip Dice, min | Max centroid shift |
|---|---|---|---|
| nearest neighbour (used) | 0.9866 | 0.9820 | 0.58 mm |
| linear + threshold (comparison) | 0.9879 | 0.9845 | 0.53 mm |

The two target sets agree with a Dice of 0.9963 on average (minimum 0.9920), and the centroid shifts stay under a
third of a 2 mm voxel, so neither method moves the lung. Choosing the assignment's rule costs about 0.001 in the
ceiling. The output masks are thresholded on the delivered grid and never resampled as labels.

## 4 What the evaluation numbers mean

- **Validation (24 patients) is optimistic.** The same patients choose the checkpoint (the best of all
  validations), the threshold and the post-processing, as the assignment prescribes for validation patients. No
  labelled patient is held out beyond them, so the unbiased score is the evaluator's Dice on the hidden test. Mean
  validation Dice [95 % bootstrap CI]: not computed yet (`validation_summary_full.csv`).
- **The resolution ceiling is a measured experiment, not an upper bound.** The round trip in section 3 shows how
  much a perfect mask loses through the 2 mm grid: about 0.012 in Dice. This is an experiment on reference masks.
  A network does not have to stay below it, because it predicts soft scores that are interpolated before the
  threshold. A model Dice close to 0.987 nevertheless indicates that resolution, not the network, limits the result.
- **There is no hidden-test Dice here.** The labels are held by the evaluator. Only volumes, component counts and
  visual checks are reported.

## 5 Geometry of the hidden test

Four questions were treated separately (`results/orientation_decision.md`, `results/quality_checks/hidden_orientation_full.csv`).

1. **Correspondence.** For the nine cases with both releases, `ct.npy` equals the NIfTI array under the identity
   transform only, among all 48 axis permutations and flips, with zero differing voxels. `pixdim.npy` equals the
   NIfTI voxel sizes. The array that is predicted on is therefore the delivered array.
2. **Directions.** The headers carry no orientation (`qform_code = sform_code = 0`), so the directions (`LAS`) come
   from four anatomical rules. The rules were validated on the 60 LCTSC CTs, whose orientation is known. For the
   left–right axis, the probability that the 10-case majority is wrong is P(X ≥ 6) = 5.2 × 10⁻⁵ at the estimated
   rule error, and 2.5 × 10⁻³ at its one-sided 95 % Clopper–Pearson bound. This assumes independent errors. The
   bound exceeds the 10⁻³ criterion. The orientation check reports this as a warning rather than a stop, because a
   wrong direction could affect what the network sees, never where the mask is written: masks are produced in the
   delivered index order, and the voxel correspondence (point 1) is verified. Were it not verified, the check would
   stop the pipeline.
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

## 7 Automatic checks and reproducibility

The pipeline runs without manual approvals. Every condition is a check with a criterion stated in advance; a failed
critical check stops the run, and a non-critical one is reported as a warning. After freezing,
`inference.validate_recipe` confirms that the recipe uses the best validation checkpoint, the patch, width and depth
that checkpoint was trained with, the threshold and post-processing that the pre-registered rule yields on the
validation sweep, and source code unchanged since freezing; and that the checkpoint was trained by this same code
(source-file hashes stored in the checkpoint) with nearest-neighbour targets (`recipe_validation_full.json`). Only
then does hidden-test inference run. Training refuses to resume from a checkpoint saved with another configuration,
other code or other targets, and never overwrites an existing best checkpoint.

The model was trained from scratch with the current code on 17 December 2026; an earlier model, trained before the
code was reorganised, is not used. Measured training time: not computed yet (`training_time_full.json`). MPS kernels
are not bit-deterministic.

## 8 Open questions

- The axis directions of the hidden arrays, confirmed by anatomy only.
- Whether any hidden patient is also an LCTSC patient. LCTSC does not name its institutions, but A. Dekker, a
  co-author of its data citation, is listed with a MAASTRO affiliation as a provider of NSCLC-Radiomics. The
  duplicate search rules out identical scans only.
- The missing `LUNG1-007/ct.npy`.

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
