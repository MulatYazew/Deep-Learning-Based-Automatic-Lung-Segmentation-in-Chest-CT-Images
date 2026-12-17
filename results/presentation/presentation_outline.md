# Presentation outline

Slides: `results/presentation/lung_segmentation_presentation.pptx` (12 slides, about 8 min 55 s at the timings below). The order follows the assignment: problem and data, preprocessing, model, training and validation, results, limitations. Every number on the slides comes from a file in `results/`; each slide names its sources. The text under each heading is the slide's speaker note.

| # | Slide | Time | Assignment point covered |
|---|---|---|---|
| 1 | Automatic lung segmentation in chest CT with a 3D U-Net | 0:20 |  |
| 2 | Problem and data: a patient-level split | 0:45 | problem, data, patient split |
| 3 | Preprocessing: one function, physical units | 1:05 | resampling, cropping, normalisation, windowing |
| 4 | Geometry checked before learning | 0:45 |  |
| 5 | Model: a residual 3D U-Net sized by a benchmark | 0:45 | architecture |
| 6 | Training choices and checkpoint selection | 0:50 | training choices, checkpoint selection |
| 7 | Augmentation: only what a scanner can produce | 0:45 | augmentation and its physical reasons |
| 8 | Per-patient validation Dice: 0.9745 ± 0.0160 | 0:55 | per-patient Dice, mean and spread |
| 9 | A fixed threshold, chosen by a rule set in advance | 0:35 | fixed inference threshold |
| 10 | A successful case and a difficult case | 1:00 | successful and difficult case |
| 11 | Hidden test: 10 / 10 masks delivered and checked | 0:30 |  |
| 12 | Limitations and one improvement | 0:40 | limitations and one improvement |

---

## 1  Automatic lung segmentation in chest CT with a 3D U-Net (0:20)

I trained a residual 3D U-Net from scratch to segment both lungs in chest CT and delivered one mask for each of the ten hidden test CTs. Headline: a mean per-patient validation Dice of 0.9745, at a threshold of 0.5 that was fixed before the hidden test was touched.

## 2  Problem and data: a patient-level split (0:45)

The task is a 3D segmentation of the union of left and right lung. LCTSC has 60 planning CTs from three institutions with expert contours. I used the designated split, by patient: the 36 LCTSC-Train patients train the network, the 24 LCTSC-Test patients, eight per site, validate it and select checkpoint and threshold. No patient appears in two sets. The test set is ten NSCLC-Radiomics CTs, a lung-cancer cohort and therefore a domain shift. The score is Dice computed once per patient on the delivered grid and then averaged, so one failed patient cannot hide in a voxel pool. The plot on the right shows the variation the model must handle: lung volumes from 2 to 7.5 litres and slice spacing from 1.25 to 3 millimetres.

## 3  Preprocessing: one function, physical units (1:05)

One function, preprocess_ct, is used for training, validation and inference. First, clipping to minus 1024 to 1000 HU, which is exactly the value range of the hidden release. Then a crop to the body plus 10 millimetres, which removes the table and air; it never cuts a lung voxel in 60 patients. Then resampling to about 2 by 2 by 3 millimetres, linear for the CT and nearest neighbour for the training masks, as the assignment prescribes. Then the lung window, minus 1000 to 400 HU mapped to zero to one. This is the normalisation: a fixed physical scale, not a per-volume z-score, which would depend on how much air and table is in the scan. Finally padding to a multiple of 16 for the four poolings. The geometry of every step is recorded and inverted exactly, so predictions come back to the delivered grid. Taking a perfect mask through this grid and back costs 1.3 percent Dice: 0.9866 on average. That is the price of the 2 millimetre grid, which I chose to fit training into the time budget.

## 4  Geometry checked before learning (0:45)

A geometric error ruins the score even with a perfect network, so geometry was verified before any training. Slices are ordered along the slice normal, the index-to-patient affine round trip is exact, and the left lung lands on the left in all 60 patients. Flipping a correct mask keeps its shape but drops the Dice to 0.66 or 0.73: an array with the right shape is not therefore aligned. For the hidden test, the header carries no orientation. I proved that the delivered arrays equal the NIfTI arrays under the identity, so they are never re-indexed and voxels cannot be misaligned. The axis directions come from anatomical rules validated on LCTSC; the residual risk is reported as a warning.

## 5  Model: a residual 3D U-Net sized by a benchmark (0:45)

The network is a four-level residual 3D U-Net with 1.4 million parameters, trained from random initialisation. Each block is two 3 by 3 by 3 convolutions with instance normalisation and leaky ReLU plus a residual shortcut; instance normalisation because the batch has only two patches. Skip connections carry the fine boundary detail that a lung mask needs. Patch, batch and width were not guessed: I benchmarked nine configurations on the Apple M4 and applied a rule fixed in advance. Memory under the headroom, at least 12 thousand training patches within the 6 hour budget, then the largest physical field of view. That gave batch 2 of 96 by 96 by 48 voxels, about 19 by 19 by 14 centimetres, enough to see both lungs' context.

## 6  Training choices and checkpoint selection (0:50)

The loss is half soft Dice and half binary cross-entropy: Dice directly targets the overlap metric, cross-entropy gives stable voxel-wise gradients early on. AdamW at 1e-3 with a 300-iteration warm-up and cosine decay. Half of the patches are centred on lung, so the network sees enough boundary. Training ran 43 epochs of 200 iterations, 8600 iterations, in a measured 5.0 hours, inside the 6 hour budget. Every second epoch the model is evaluated on the full validation volumes; the checkpoint with the best mean validation Dice is kept, which was epoch 31. The mean validation Dice reaches 0.96 after 1200 iterations; the minimum over patients, in orange, is much noisier, which is why I report the spread and not only the mean.

## 7  Augmentation: only what a scanner can produce (0:45)

Augmentation should only create images that a CT scanner could really produce. Small rotations, at most 10 degrees about the body axis and 5 about the others, model patient positioning on the table; they are defined in millimetres, so they stay rigid despite anisotropic voxels. Scaling by 0.9 to 1.1 models different body sizes. Contrast and offset changes of a few percent and 20 HU model scanner calibration; noise up to 15 HU and mild blur model dose and reconstruction kernel. The mask follows the image with nearest neighbour, so it stays binary. What I did not do matters as much: no left-right mirroring, because the heart is on the left, and a mirrored chest would be situs inversus, an anatomy the test set does not contain. And no arbitrary intensity remapping, because HU are physical.

## 8  Per-patient validation Dice: 0.9745 ± 0.0160 (0:55)

On the 24 validation patients the mean Dice is 0.9745 with a standard deviation of 0.016; the bootstrap 95 percent interval of the mean is 0.968 to 0.980; the median is 0.9755; the worst patient is at 0.925. The median HD95 is 2.5 millimetres. Every dot is one patient. Site 1 is almost at the level of the grid round trip, site 2 is clearly harder. The threshold is 0.5, fixed before the hidden test. These numbers are optimistic, because the same patients chose the checkpoint and the threshold; the unbiased number is the evaluator's Dice on the hidden test.

## 9  A fixed threshold, chosen by a rule set in advance (0:35)

The threshold and the post-processing were chosen by a rule written down before any of these scores existed. The threshold stays at 0.5 unless another value gains more than 0.002 in mean Dice; none did, so 0.5 is fixed. For post-processing, size_filter is preferred unless keep_2 is better by at least 0.002, because keeping only two components could delete a lung split in two by a tumour. The difference was 0.0016, so size_filter. The scores are also well calibrated, with an expected calibration error of 0.0012.

## 10  A successful case and a difficult case (1:00)

Both rows are validation patients with the final recipe: reference in green, prediction in purple, false positives in orange, false negatives in blue. Top, the success: S3-202, Dice 0.992. The contours coincide; the only differences are single voxels along the boundary and at the hilar vessels. Bottom, the difficult case: S2-204, Dice 0.928, the worst patient. Two error types. First, missed lung at the bases above the diaphragm, in blue, where partial volume makes the boundary ambiguous; also errors around the hilum. Second, a false positive in the air outside the body, at the edge of the field of view next to the arm, in orange. It is larger than one percent of the predicted volume, so size_filter keeps it, and it pushes HD95 to 128 millimetres. keep_2 would have removed it, but I did not change the rule after seeing this case.

## 11  Hidden test: 10 / 10 masks delivered and checked (0:30)

Only after the recipe was frozen and validated did the pipeline touch the hidden test. All ten masks pass the submission check: shape equal to the delivered CT, uint8, values zero and one, none empty, and both hidden releases unchanged. Re-predicting two cases reproduces them bit for bit. Without labels I can only check plausibility: lung volumes from 2.6 to 6.4 litres, inside the training range. The Dice is computed by the evaluator.

## 12  Limitations and one improvement (0:40)

The main limitations: only 36 training patients; a validation score that is optimistic because the same patients selected the model; a domain shift to a lung-cancer test set, where tumours and effusions look unlike LCTSC; hidden-test axis directions that rest on anatomy; and of course no clinical validation. The one improvement I would make first is the grid. A perfect mask already loses 1.3 percent Dice on the 2 by 2 by 3 millimetre grid, which is about the same size as the remaining gap between my validation score and that round trip. Training on a 1.5 millimetre in-plane grid, or with soft, linearly resampled targets, attacks that loss directly. Thank you.
