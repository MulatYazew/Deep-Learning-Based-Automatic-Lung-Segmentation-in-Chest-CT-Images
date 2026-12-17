# Examiner questions with project-specific answers

Numbers cite this project's files. ⟨PENDING⟩ marks a value that exists only after training and the frozen-recipe
evaluations. It must be read from the named table and never guessed.

## A. CT physics and data

**1. How do you convert stored values to HU, and how do you know you did it exactly once?**
HU = RescaleSlope·SV + RescaleIntercept, per slice, in float32 (`dicom_reader.load_ct_series`). For the middle slice
of every CT I recompute the value with `pydicom.apply_modality_lut` and compare. The max |Δ| is 0 HU in all 60 CTs
(CT-reconstruction check, tolerance 0.5 HU). Applying it twice would shift air from −1000 to about −2000 HU, which the check would catch.
The course helper casts to int16 *before* rescaling; I avoid that.

**2. Why a fixed window instead of z-score normalisation?**
HU is a calibrated physical scale (water 0, air −1000), so the same tissue has the same value across scanners. A fixed
window [−1000, 400] → [0, 1] keeps that meaning. Per-volume z-scoring would make intensities depend on the field of
view and on body size. Lab L08 makes the distinction: windowing selects information, normalisation rescales it.

**3. Why clip to [−1024, 1000]?**
Every hidden CT has min −1024 and max exactly +1000 (`results/tables/hidden_inventory.csv`), so the release was
clipped. Clipping the training data identically removes a train/test difference (D-HUCLIP). Inside the window
[−1000, 400] the clip only affects values outside the window and the padding.

**4. Which metadata is missing, and how do you report it?**
Missingness is reported with its denominator, 120 series rows (`results/tables/metadata_missingness.csv`):
PatientAge 80/120, SeriesDescription 23/120, SeriesDate 22/120, Manufacturer 21/120, SeriesNumber 1/120 (the
Plastimatch case `Test-S1-101`). None of these fields is needed for geometry, which comes from the per-slice headers.

## B. Geometry

**5. How are slices ordered, and why not by InstanceNumber?**
By $t_k=\mathbf n\cdot\mathbf p_k$, with $\mathbf n=\mathbf u\times\mathbf v$ from ImageOrientationPatient (Lab L01).
InstanceNumber and file names are not geometry. `tests/test_geometry.py` writes a synthetic series with shuffled files
and deliberately wrong InstanceNumbers, and the reconstruction is exact.

**6. Write the index→LPS affine. Where is the classic trap?**
$\mathbf x=\mathbf p_0+i\Delta_c\mathbf u+j\Delta_r\mathbf v+k\delta\mathbf n$. The trap: PixelSpacing is
[row spacing, column spacing], and the column index *i* moves along **u** with step Δc. The CT-reconstruction check tests: round trip on
1000 random voxels with error 1.1 × 10⁻¹³ voxels; the affine reproduces every ImagePositionPatient within
3 × 10⁻⁵ mm.

**7. How do you rasterise contours, and how good is it?**
Vertices go through $A^{-1}$ to fractional indices, then `skimage.draw.polygon` (voxel centres inside), with the
even–odd rule so nested contours become holes; only CLOSED_PLANAR contours are used. The vertex→boundary distance has
median ≤ 0.375 voxel and p95 ≤ 0.515 voxel over all 60 patients (mask-rasterisation check). The residual ±0.5 voxel is the fill
convention itself.

**8. rt_utils gives almost the same masks. Doesn't that prove correctness?**
No. Agreement (Dice 0.993–0.997 on 5 patients, `results/tables/rtutils_comparison_full.csv`) only shows two
implementations agree. With the slice order reversed, Dice drops to 0.55–0.69. Correctness comes from physical
checks: the L/R centroids via the affine (60/60), the contour-plane distance (≤ 0.0001 mm) and the visual overlays.

**9. Why are equal shapes not enough?**
Flipping the mask of `Test-S1-101` keeps its shape (512, 512, 130) but gives Dice 0.659 (S–I flip) and 0.732 (L–R
flip) (`results/tables/flip_demo_full.json`).

**10. The hidden NIfTI has no orientation codes. How did you decide its orientation?**
I used anatomical rules validated on 60 LCTSC CTs with known DICOM orientation: LR axis 60/60, posterior bone 59/60,
heart left 55/60, lung centroid inferior 56/60. On the hidden test the votes are LAS 9/10 on the LR axis and 10/10
on the others. A majority of 10 votes is wrong when ≥ 6 are wrong, so P(majority wrong) = P(X ≥ 6), X ~ Bin(10, p).
For LR that is 5.2 × 10⁻⁵ at p̂ = 5/60, and **2.5 × 10⁻³** at the 95 % Clopper–Pearson upper bound p_u = 0.167, above
my pre-set 10⁻³. An earlier version reported P(X ≥ 9) = 1.8 × 10⁻⁹: the tail of the observed split, mislabelled.
I corrected it and did not move the threshold. The verdict stays provisional, and proceeding needed an explicit
decision with the corrected numbers (D-ORIENT-STATS). The binomial model also assumes independent errors, which a
shared cause such as a hilar tumour mistaken for heart (LUNG1-009) violates. These directions decide how LCTSC is
reoriented for training. Voxel correspondence is a separate question, answered by array equality (Q34). The first
attempt failed (right-lung-larger rule, 45/60) and is documented (D-G3-ATTEMPT1).

**11. Can anatomy prove exact voxel correspondence?**
No: an off-by-one shift would be invisible. That is why the hidden arrays are **never re-indexed**. The canonical
layout *is* the hidden layout (LAS), and `restore_to_grid` returns the mask in the delivered index order. The remaining
risk is a wrong axis direction, bounded by the analysis above. Exact correspondence comes from equality with the
delivered `ct.npy` instead (Q34).

## C. Preprocessing

**12. Why must preprocessing be input-only?**
The hidden test has no labels, so every crop, resampling and reorientation rule must run on the CT alone. The crop
uses a body mask (> −500 HU), never the lung mask, and it cuts 0 lung voxels in all 60 patients (min margin 2.5 mm,
preprocessing check).

**13. Explain the resampling map and its inverse.**
The output shape is explicit, $n_\text{out}=\mathrm{round}(n_\text{in}s/t)$, and the zoom is $z=n_\text{in}/n_\text{out}$.
The centre-aligned forward map is $c=(o+½)z-½$ and the inverse is $o=(c+½)/z-½$, both implemented with
`ndi.affine_transform`. There is no `zoom()` rounding. On an asymmetric phantom with unusual axis codes, the
nearest-neighbour round trip at native spacing is exact (`tests/test_preprocessing.py`).

**14. What is the "preprocessing resolution ceiling"?**
It is the Dice of the reference mask after going model grid → original grid: the best a perfect model could score.
It depends on how the label is moved to the model grid. Measured on the 36 training patients
(`results/tables/g4_roundtrip_label_interp_comparison.csv`):
- nearest-neighbour targets (what the assignment prescribes, and what the model is trained on): mean **0.9866**,
  min 0.9820;
- linear + threshold targets, for comparison: mean **0.9879**, min 0.9845;
- the two kinds of target agree with each other at Dice 0.9963 (min 0.9920); centroid shifts are ≤ 0.58 mm, well
  under one 2 mm voxel.

Both are WARN against the 0.99 target, and the cause is partial volume at 2 mm. Following the assignment costs
about 0.001 Dice of ceiling.

**15. Why do you restore soft scores and threshold afterwards?**
Interpolating a binary mask and then thresholding on a coarse grid adds staircase error twice. Linear interpolation
of the score followed by one threshold on the delivered grid places the boundary at sub-voxel precision.

**16. How do you guarantee identical preprocessing in training and inference?**
There is one function, `preprocessing.preprocess_ct`. It ends with float16 quantisation, so the float16 training
cache and the inference path are bit-identical. The preprocessing check measures max |Δ| = 0 between the training path (native LPS +
codes) and the inference path (canonical int16 array + canonical codes).

## D. Model, training and hardware

**17. Why InstanceNorm and not BatchNorm?**
Batches hold 2 patches. BatchNorm statistics from 2 samples are noisy and differ between training (batch statistics)
and inference (running averages). InstanceNorm normalises each patch's own feature maps.

**18. What is the receptive field, and is it enough?**
The theoretical value is 82 voxels per axis = 164 × 164 × 246 mm on the 2×2×3 mm grid. That covers most of a
hemithorax. The effective receptive field is smaller (centre-weighted), which is one reason for the 128×128×64 patch
(256×256×192 mm).

**19. How did you choose patch and batch size?**
From a measured MPS benchmark (`results/tables/mps_benchmark.csv`, timed iterations, memory sampled after forward,
backward and step). The rule was fixed before looking: peak memory within the headroom (12 GB − 20 %), at least
12 000 training patches in the 6 h budget, then the largest field of view. Result ⟨PENDING
`results/tables/selected_config_full.json`⟩.

**20. What does the overfit test prove?**
That the pipeline can learn: labels are aligned, the loss is correct, the optimiser works. Result ⟨PENDING
`results/tables/overfit_full.csv`⟩. It says nothing about generalisation, and it is a diagnostic: it does not stop
the run.

**21. Did training fit the time budget?**
⟨PENDING `results/tables/training_time_full.json`⟩. The training plan converts the benchmark into a number of epochs
for the 6 h budget, including validation on all 24 validation patients. A synthetic benchmark can underestimate the
real step (patch sampling, augmentation on the CPU, host→device copies), so the training-budget check also compares
the measured time with the budget and reports an overrun as a warning instead of hiding it.

**22. Why soft Dice + BCE, and how does it differ from the evaluation Dice?**
Soft Dice optimises overlap and ignores the dominant background; BCE gives stable per-voxel gradients early in
training. The evaluation Dice is binarised, has no ε, and is computed once per patient on the full delivered grid.

**23. Why cosine decay instead of Lab L11's ReduceLROnPlateau?**
The budget is a fixed number of iterations. A plateau scheduler would react to a noisy validation Dice;
cosine decay is deterministic given the budget.

**24. Why no left–right mirroring?**
It would create situs-inversus anatomy (heart on the right), which does not occur in the test population. The
network would waste capacity and could confuse Lung_L and Lung_R context.

## E. Evaluation and honesty

**25. Why average Dice per patient instead of pooling voxels?**
Pooling lets large patients dominate and hides failures. In the assignment example, per-patient Dice of 1.0 and 0.0
average to 0.5, whereas pooled Dice is ≈ 0.952 (`tests/test_metrics.py`).

**26. Why report HD95 and ASSD as well?**
Dice is an overlap metric and insensitive to small distant errors. HD95 = max of the directed 95th percentiles, ASSD
is the mean symmetric surface distance, both in mm with spacing in array-axis order (Taha & Hanbury 2015).
Undefined values are NaN with a flag.

**27. What is your validation result and its uncertainty?**
⟨PENDING `results/tables/validation_summary_full.csv`: mean ± SD, median, bootstrap 95 % CI over n = 24, per-site
breakdown⟩. It is **optimistic** (Q36). The unbiased number is the evaluator's Dice on the hidden test.

**28. Which data did the model see?**
Training used the 36 `LCTSC-Train-*` patients only. The 24 `LCTSC-Test-*` patients were used for validation:
checkpoint, threshold and post-processing. The hidden CTs were used only for inference with the frozen recipe; no
choice depends on them, and the recipe validation runs before any hidden-test prediction.

**29. What does your calibration analysis show?**
⟨PENDING ECE from `results/tables/postproc_selection_full.json`⟩. Guo et al. study classifiers. For segmentation,
voxels are not independent and a sigmoid score is not automatically a probability, so this is a descriptive check
only.

**30. Is your model clinically valid?**
No. Good Dice on LCTSC is not clinical validation: there is a domain shift (NSCLC tumours, atelectasis), a possible
contour-convention difference (tumour, bronchi), only 36 training patients, and no prospective or reader study.

## F. Software design

**31. How is the code organised, and why?**
A `src/` package with one responsibility per module and strict layers (utils → geometry → readers → preprocessing →
dataset → training/evaluation → inference; visualization on top, imported by no one). `config/config.py` is the single
source of parameters. The central notebook only calls functions and shows code with `inspect.getsource`. 125 unit
tests import the same functions.

**32. How is the hidden test protected against accidental writes?**
Both hidden releases are read-only: nothing ever writes into them, and `ct.npy` is even opened memory-mapped
read-only. Predictions are staged in `results/predictions/`. Only `inference.export_masks` builds the deliverable, as a
**copy** in the assignment's layout (`results/submission/hidden_test_dataset/<patient>/{ct.npy, pixdim.npy,
lung_mask.npy}`). It refuses unless the frozen recipe has passed the automatic recipe validation and the
SHA-256 hash of every input file is unchanged, and it re-checks the hashes afterwards. Smoke runs write only to
`work/smoke_masks/` (`tests/test_submission.py`).

**33. How do you make sure the notebook does not run stale code?**
Module hashes are recorded at import. Every quality-check cell recomputes them and fails if a module changed
(restart required). Reported runs always use a fresh papermill kernel.

## G. Questions added after the external review

**34. How do you know your masks are on the delivered grid?**
By array equality, not by anatomy. For every case with both releases, `data_analysis.compare_hidden_releases` checks
the delivered `ct.npy` against the NIfTI array under all 48 axis permutation/flip transforms: only the identity
matches, and `pixdim.npy` equals the NIfTI voxel size ⟨PENDING re-run of the hidden-orientation check: `results/tables/hidden_release_comparison_full.csv`⟩.
The network predicts on `ct.npy` itself (memory-mapped read-only), and `restore_to_grid` returns the mask in that
index order, so `mask.shape == np.load("ct.npy").shape` holds by construction and is re-checked by the validator.
Anatomy only decides the axis *directions* used to reorient LCTSC for training. A wrong vote such as the LR dissent of
`LUNG1-009` cannot misalign the output voxels, because hidden arrays are never re-indexed. A wrong *direction* would,
however, show the network mirrored anatomy, which is why the direction verdict stays provisional (Q10).

**35. Why not simply keep the 2 largest connected components?**
In LCTSC each lung is one connected structure, so keep-2 looks harmless on validation. The hidden test is
NSCLC-Radiomics: a large central tumour, atelectasis or effusion can split one lung into two large parts. Keep-2 would
then silently delete real lung, and with no labels I could never see it. I therefore pre-registered a decision rule
before any post-processed Dice existed (D-POST-PREREG): candidates none / keep_2 / size_filter (remove components
< 1 % of the predicted volume, no count cap). If keep_2 and size_filter differ by < 0.002 mean validation Dice, I take
size_filter. Changing the rule after seeing hidden outputs would be test-set tuning. ⟨PENDING: selected rule and
validation numbers from `results/tables/ablation_threshold_post_full.csv`⟩.

**36. Why is your validation Dice optimistic?**
The same 24 validation patients chose the checkpoint (the maximum of many noisy validation means), the threshold and
the post-processing. Each choice picks the option that happens to suit these patients, so the selected score is
biased upwards (a winner's-curse effect). This is the assignment's protocol, and no labelled patient is held out
beyond the validation set, so the unbiased score is the evaluator's Dice on the hidden test. The resolution ceiling
measured by the preprocessing check (round-trip Dice 0.987 mean, 0.982 min at 2 × 2 × 3 mm with nearest-neighbour
targets) is a measured experiment, not a strict bound: if the validation Dice comes close to it, resolution rather
than the network limits the result ⟨PENDING comparison in `results/tables/headline_results.csv`⟩.

## H. Questions on open points

**Q. Why did you retrain the model from scratch at the end?**
An earlier model had been trained before the code was reorganised and with linear-plus-threshold targets. Rather
than prove that the reorganised code reproduces the old code, I trained a new model with the final code and with the
assignment's nearest-neighbour targets. Each checkpoint now stores the hashes of the code that trained it, and the
recipe validation refuses a checkpoint trained by other code or with other targets (D-RETRAIN, D-LABEL-INTERP).

**Q. How do you know the mask for LUNG1-007 is on the right grid, when there is no `ct.npy`?**
I cannot prove it for that case. It is predicted from `CT.nii.gz` on the array exactly as loaded. For the other nine
cases, `ct.npy` equals the NIfTI array under the identity transform alone, so the same layout is the best available
assumption. Shape, voxel sizes, header codes and hashes are recorded, a `NOTE.txt` says the correspondence is not
verified, and I asked the instructor.

**Q. Why is `LCTSC-Test` used for validation and not as a test set?**
It is the challenge's designated split: train on the designated training cases, use validation patients to select
the model, threshold and post-processing, and test on the hidden set. Using all 24 `LCTSC-Test-*` patients for
validation gives a much narrower confidence interval than 9 patients carved out of the training set, at the price of
having no labelled patient held out beyond validation.

**Q. Why `size_filter` rather than keeping the two largest components?**
The rule was fixed before any post-processed validation Dice existed. The best mean validation Dice wins, but
`size_filter` wins a near-tie (within 0.002). In the hidden cohort a tumour or collapsed lobe can split one lung into
several large pieces. Keeping only two components would delete one of them, whereas removing pieces below 1 % of the
predicted volume cannot. Choosing this after seeing hidden outputs would have been tuning on the test set.

