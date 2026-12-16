# Examiner questions with project-specific answers

Numbers cite this project's files. ⟨PENDING⟩ marks a value that exists only after training and the approved
evaluations. It must be read from the named table and never guessed.

## A. CT physics and data

**1. How do you convert stored values to HU, and how do you know you did it exactly once?**
HU = RescaleSlope·SV + RescaleIntercept, per slice, in float32 (`dicom_reader.load_ct_series`). For the middle slice
of every CT I recompute the value with `pydicom.apply_modality_lut` and compare. The max |Δ| is 0 HU in all 60 CTs
(G1, tolerance 0.5 HU). Applying it twice would shift air from −1000 to about −2000 HU, which the check would catch.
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
[row spacing, column spacing], and the column index *i* moves along **u** with step Δc. G1 checks: round trip on
1000 random voxels with error 1.1 × 10⁻¹³ voxels; the affine reproduces every ImagePositionPatient within
3 × 10⁻⁵ mm.

**7. How do you rasterise contours, and how good is it?**
Vertices go through $A^{-1}$ to fractional indices, then `skimage.draw.polygon` (voxel centres inside), with the
even–odd rule so nested contours become holes; only CLOSED_PLANAR contours are used. The vertex→boundary distance has
median ≤ 0.375 voxel and p95 ≤ 0.515 voxel over all 60 patients (G2). The residual ±0.5 voxel is the fill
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
G4).

**13. Explain the resampling map and its inverse.**
The output shape is explicit, $n_\text{out}=\mathrm{round}(n_\text{in}s/t)$, and the zoom is $z=n_\text{in}/n_\text{out}$.
The centre-aligned forward map is $c=(o+½)z-½$ and the inverse is $o=(c+½)/z-½$, both implemented with
`ndi.affine_transform`. There is no `zoom()` rounding. On an asymmetric phantom with unusual axis codes, the
nearest-neighbour round trip at native spacing is exact (`tests/test_preprocessing.py`).

**14. What is the "preprocessing resolution ceiling"?**
It is the Dice of the reference mask after going model grid → original grid: the best a perfect model could score.
It depends on how the label is moved to the model grid. Measured on 36 patients
(`results/tables/g4_roundtrip_label_interp_comparison.csv`):
- linear + threshold targets (what the current checkpoint was trained on): mean **0.9879**, min 0.9845;
- nearest-neighbour targets (what the assignment prescribes for categorical masks): mean **0.9866**, min 0.9820;
- the two kinds of target agree with each other at Dice 0.9963 (min 0.9920); centroid shifts are ≤ 0.58 mm, well
  under one 2 mm voxel.

Both are WARN against the 0.99 target, and the cause is partial volume at 2 mm. Nearest is more faithful to the
assignment but costs about 0.001 Dice of ceiling. Using it would need retraining (D-LABEL-INTERP).

**15. Why do you restore soft scores and threshold afterwards?**
Interpolating a binary mask and then thresholding on a coarse grid adds staircase error twice. Linear interpolation
of the score followed by one threshold on the delivered grid places the boundary at sub-voxel precision.

**16. How do you guarantee identical preprocessing in training and inference?**
There is one function, `preprocessing.preprocess_ct`. It ends with float16 quantisation, so the float16 training
cache and the inference path are bit-identical. G4 measures max |Δ| = 0 between the training path (native LPS +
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
From a measured MPS benchmark (`results/tables/mps_benchmark.csv`, 20 timed iterations each, memory sampled after
forward, backward and step). The rule was fixed before looking: peak ≤ 9.6 GB (12 GB − 20 %), ≥ 12 000 patches in
the 6 h budget, then the largest field of view. Result: batch 2 × 128×128×64, 3.04 s/it, 5.3 GB.

**20. What does the overfit test prove?**
That the pipeline can learn: labels are aligned, the loss is correct, the optimiser works. One patient reached Dice
0.971 after 250 iterations (`results/tables/overfit_full.csv`). It says nothing about generalisation.

**21. Your training took longer than estimated. Why?**
The G6 benchmark (3.04 s/it) timed device-resident synthetic batches. It excluded the patch sampler, the real
augmentation (rotations and zoom on the CPU) and host→device copies. Measured: median 751 s per 200-iteration epoch
= 3.64 s/it, plus 61 s per validation. Measured by wall clock over 13 epochs (including checkpoints and logging):
760 s per epoch, so **6.75 h** for 32 epochs instead of the approved 6.0 h and the benchmark's 5.89 h. I let the run
finish without cutting the cosine schedule, because a shorter schedule would change the approved recipe. I reported
the overrun (D-TIME-OVERRUN.v3), and G6 now checks the measured time (`training.estimate_from_log`). Lesson: benchmark
the full training step.

**22. Why soft Dice + BCE, and how does it differ from the evaluation Dice?**
Soft Dice optimises overlap and ignores the dominant background; BCE gives stable per-voxel gradients early in
training. The evaluation Dice is binarised, has no ε, and is computed once per patient on the full delivered grid.

**23. Why cosine decay instead of Lab L11's ReduceLROnPlateau?**
The budget is a fixed number of iterations (6400). A plateau scheduler would react to a noisy 9-patient validation
Dice; cosine decay is deterministic given the budget.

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
⟨PENDING `results/tables/validation_summary_full.csv`: mean ± SD, median, bootstrap 95 % CI over n = 9⟩. With
n = 9, one patient moves the mean by ≈ 1/9 of its deviation, so the CI is wide by construction. It is also
**optimistic** (Q36). My headline number is the internal test (n = 24) ⟨PENDING
`results/tables/internal_test_summary.csv`⟩.

**28. How do you know the internal test was not peeked at?**
The guard (`dataset.guard_internal_test`) raises for any model access before `work/frozen_recipe.json` exists, and it
logs every access (`results/tables/internal_test_access_log.csv`). G7 checks that every model access happened after
freezing and that there is exactly one evaluation run. The git history shows the recipe commit before the evaluation.

**29. What does your calibration analysis show?**
⟨PENDING ECE from `results/tables/postproc_selection_full.json`⟩. Guo et al. study classifiers. For segmentation,
voxels are not independent and a sigmoid score is not automatically a probability, so this is a descriptive check
only.

**30. Is your model clinically valid?**
No. Good Dice on LCTSC is not clinical validation: there is a domain shift (NSCLC tumours, atelectasis), a possible
contour-convention difference (tumour, bronchi), only 27 training patients, and no prospective or reader study.

## F. Software design

**31. How is the code organised, and why?**
A `src/` package with one responsibility per module and strict layers (utils → geometry → readers → preprocessing →
dataset → training/evaluation → inference; visualization on top, imported by no one). `config/config.py` is the single
source of parameters. The central notebook only calls functions and shows code with `inspect.getsource`. 101 tests
(all passing) import the same functions.

**32. How is the hidden test protected against accidental writes?**
Both hidden releases are read-only: nothing ever writes into them, and `ct.npy` is even opened memory-mapped
read-only. Predictions are staged in `results/predictions/`. Only `inference.export_masks` builds the deliverable, as a
**copy** in the assignment's layout (`results/submission/hidden_test_dataset/<patient>/{ct.npy, pixdim.npy,
lung_mask.npy}`). It refuses without the frozen recipe, a frozen `APPROVAL-HIDDEN-WRITE` decision-log row, and
unchanged SHA-256 hashes of every input file, and it re-checks the hashes afterwards. Smoke runs write only to
`work/smoke_masks/` (`tests/test_submission.py`).

**33. How do you make sure the notebook does not run stale code?**
Module hashes are recorded at import. Every gate cell recomputes them and fails if a module changed (restart
required). Gate-qualifying runs always use a fresh papermill kernel.

## G. Questions added after the external review

**34. How do you know your masks are on the delivered grid?**
By array equality, not by anatomy. For every case with both releases, `data_analysis.compare_hidden_releases` checks
the delivered `ct.npy` against the NIfTI array under all 48 axis permutation/flip transforms: only the identity
matches, and `pixdim.npy` equals the NIfTI voxel size ⟨PENDING G3 re-run: `results/tables/hidden_release_comparison_full.csv`⟩.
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
The same 9 validation patients chose the checkpoint (maximum of 16 noisy validation means), the threshold and the
post-processing. Each choice picks the option that happens to suit these 9 patients, so the selected score is biased
upwards (a winner's-curse effect). The internal test, 24 patients never seen before freezing and evaluated once, is
the unbiased estimate and my headline result. The G4 resolution ceiling (round-trip Dice 0.988 mean, 0.985 min at
2 × 2 × 3 mm with linear+threshold targets; 0.987 / 0.982 with nearest) bounds both from above: if the internal-test Dice is within 0.01 of it, resolution, not the network,
dominates the remaining error ⟨PENDING comparison in `results/tables/headline_results.csv`⟩.

## H. Questions on the final deviations and open points

**Q. Your training targets were not resampled with nearest neighbour, as the assignment asks. Why, and does it
matter?**
The targets were made by linear interpolation of the 0/1 mask and a 0.5 threshold. I noticed this after training had
started, and retraining would have taken about 7 h. I measured the effect instead, on all 36 development patients
(`results/tables/g4_roundtrip_label_interp_comparison.csv`). Round-trip Dice is 0.9879 for the method used and
0.9866 for nearest neighbour. The two target sets agree at Dice 0.9963. Neither method shifts a lung centroid by more
than 0.6 mm. So the effect is small, but I report it as a deviation, not as compliance. The output masks follow the
rule: they are thresholded on the delivered grid, never resampled as labels.

**Q. How do you know the mask for LUNG1-007 is on the right grid, when there is no `ct.npy`?**
I cannot prove it for that case. It is predicted from `CT.nii.gz` on the array exactly as loaded. For the other nine
cases, `ct.npy` equals the NIfTI array under the identity transform alone, so the same layout is the best available
assumption. Shape, voxel sizes, header codes and hashes are recorded, a `NOTE.txt` says the correspondence is not
verified, and I asked the instructor.

**Q. Is the internal test really untouched?**
No, and I do not call it that. Before freezing, its images and labels were read for quality checks: orientation-rule
validation, QC gallery, crop safety and the `rt_utils` comparison. Its images were also read for the duplicate search.
None of these reads trained or selected anything, and every model access came after freezing; the access log and
check G7 show this. `docs/internal_test_provenance.md` lists each read and its possible influence.

**Q. Your code was reorganised after training started. How do you know the checkpoint runs as it was trained?**
The training-time code was extracted from the commit that started the run, with one line restored that was edited
28 s after the training cell began. File hashes are recorded. An equivalence check runs that code and the current
code on the same inputs and compares the results: architecture, configuration, preprocessing, `GridMapping`,
training targets, `restore_to_grid`, and end-to-end scores and Dice on validation patients
(`results/tables/equivalence_reference_full.csv`).

**Q. Why `size_filter` rather than keeping the two largest components?**
The rule was fixed before any post-processed validation Dice existed. The best mean validation Dice wins, but
`size_filter` wins a near-tie (within 0.002). In the hidden cohort a tumour or collapsed lobe can split one lung into
several large pieces. Keeping only two components would delete one of them, whereas removing pieces below 1 % of the
predicted volume cannot. Choosing this after seeing hidden outputs would have been tuning on the test set.

