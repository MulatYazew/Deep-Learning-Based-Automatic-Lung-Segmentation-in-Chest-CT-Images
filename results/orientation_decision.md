# Orientation of the hidden test arrays

**Verdict.** The voxel correspondence between the two hidden releases is **verified** (9/9 cases with both). The
axis directions `LAS` rest on anatomy: well supported, but above the pre-registered risk criterion on two axes, which
the hidden-orientation check reports as a **warning**, not a stop. The masks are written in the delivered index order
in every case, so a wrong direction could affect what the network sees, never where the mask is written.

Evidence: `results/quality_checks/hidden_orientation_full.csv`, `results/tables/canonical_codes_full.json`,
`results/tables/hidden_release_comparison_full.csv`, `results/tables/landmark_validation_lctsc_full.csv`,
`results/tables/landmark_hidden.csv` and `figures/02_geometry/hidden_vs_train_canonical.png`. Decisions:
`D-G3-ATTEMPT1`, `D-ORIENT`, `D-ORIENT-STATS` (earlier decision ids keep their original names).

## 1 What the hidden release provides
- `dataset/hidden_test_nifti/LUNG1-xxx/CT.nii.gz`, 10/10 cases with a CT. `LUNG1-007` is present in this release.
- Array shape (512, 512, Z) with Z = 88–134; int16; HU exactly in [−1024, 1000].
- NIfTI `qform_code = sform_code = 0`. The header therefore carries **no orientation**. `nibabel.aff2axcodes` would
  return its fallback affine ("LAS"), which is **not evidence**.
- Zooms (0.977, 0.977, 3.0) mm or (0.9766, 0.9766, 3.0) mm. By the NIfTI-1 standard, pixdim[1..3] are the spacings of
  array axes 0..2, so the spacing is already in array-axis order.
- Consistency check: axis 2 has the 3.0 mm spacing and 88–134 elements (PASS).
- `dataset/hidden_test_dataset/LUNG1-xxx/{ct.npy, pixdim.npy}`, the release named in the assignment, has 9 cases;
  `LUNG1-007` has `pixdim.npy` but no `ct.npy`.
- **Release comparison** (`data_analysis.compare_hidden_releases`, all 48 permutation/flip transforms, tests in
  `tests/test_hidden_release.py`): for all 9 cases with both files, `ct.npy` equals the NIfTI array under the identity
  transform and under no other, with 0 differing voxels, the same slice order, and `pixdim.npy` equal to the NIfTI
  zooms (maximum difference 0.0 mm). Predictions use the delivered `ct.npy` (memory-mapped, read-only) in its own index
  order; `LUNG1-007` uses the NIfTI array exactly as `nibabel` loads it, with a `NOTE.txt` next to its mask.

## 2 Independent anatomical verification (input-only rules, validated on LCTSC)

| Rule (`data_analysis.landmark_orientation`) | Correct on 60 LCTSC CTs (known DICOM orientation) |
|---|---|
| LR vs AP axis: chest wider than deep | 60/60 |
| AP sign: bone centroid posterior | 59/60 |
| LR sign: heart (mediastinal soft tissue) on the patient's left — primary | 55/60 |
| LR sign: right lung larger — auxiliary, reported only | 45/60 |
| SI sign: lung-volume centroid in the inferior half | 56/60 |

A first attempt used the auxiliary LR rule as the primary one. With a "unanimous" criterion the check failed, and the
failure is recorded as `D-G3-ATTEMPT1`. The criterion was then fixed *before* re-running: each rule must be ≥ 85 %
accurate on LCTSC, and the per-axis majority over the 10 hidden cases must have a binomial probability of being wrong
< 10⁻³.

Hidden-test votes: `LAS` in 9/10 cases on the LR axis and 10/10 on the AP and SI axes.

### 2.1 Corrected statistics of the vote

Model: each case's rule errs independently with probability p (X ~ Binomial(n = 10, p) wrong votes). The majority is
**wrong when X ≥ ⌊n/2⌋ + 1 = 6**, and X = 5 is a tie (undecided). The earlier report gave P(X ≥ 9), the tail of the
*observed* 9-vs-1 split, and called it "P(majority wrong)": a mislabelled quantity that understated the vote's error
probability by about four orders of magnitude. p is estimated from 60 LCTSC cases, so its one-sided 95 %
Clopper–Pearson upper bound p_u is also used.

| Axis | Votes | Rule errors (LCTSC) | p̂ | p_u (95 %) | P(X ≥ 6) at p̂ | **P(X ≥ 6) at p_u** | P(tie) at p_u | Posterior P(wrong \| split) at p_u | Old value (P(X ≥ k)) |
|---|---|---|---|---|---|---|---|---|---|
| 0 = L | 9/10 | 5/60 | 0.083 | 0.167 | 5.2 × 10⁻⁵ | **2.5 × 10⁻³** | 1.3 × 10⁻² | 2.7 × 10⁻⁶ | 1.8 × 10⁻⁹ |
| 1 = A | 10/10 | 1/60 | 0.017 | 0.077 | 4.3 × 10⁻⁹ | **3.2 × 10⁻⁵** | 4.5 × 10⁻⁴ | 1.6 × 10⁻¹¹ | 1.7 × 10⁻¹⁸ |
| 2 = S | 10/10 | 4/60 | 0.067 | 0.146 | 1.5 × 10⁻⁵ | **1.2 × 10⁻³** | 7.6 × 10⁻³ | 2.2 × 10⁻⁸ | 1.7 × 10⁻¹² |

(Computed with `data_analysis.majority_error_prob`, `error_rate_upper_bound`, `posterior_majority_wrong`; regression
tests in `tests/test_orientation_stats.py`.)

**Consequence for the check.** The pre-registered criterion is P(majority wrong) < 10⁻³. With the corrected,
conservative statistic (at p_u), the **LR axis (2.5 × 10⁻³) and the SI axis (1.2 × 10⁻³) do not meet it**. The
threshold is not changed. The check records this as a failed, non-critical row: it would stop the pipeline only if
the voxel correspondence were not verified, because only then could a direction error misplace the mask. The
instructor is asked to confirm the convention (email draft, question 1).

**Assumptions and limits.**
- *Independence* is doubtful. All hidden cases come from one institution and conversion pipeline, and the LR rule
  fails for a shared reason: soft tissue other than the heart, e.g. a hilar tumour, counted as mediastinum. Correlated
  errors make every number above optimistic.
- *Transfer:* the error rates were measured on LCTSC (3 institutions, few large tumours), not on NSCLC-Radiomics,
  where tumours and atelectasis are common. On LCTSC the LR errors are spread over sites (S1 2/20, S2 1/20, S3 2/20).
- The posterior uses the observed margin but needs an equal prior and the same independence. It is reported, not used
  for the check.
- **These probabilities support the decision; they do not prove it.**

### 2.2 Case-by-case review (numerical table `results/tables/landmark_hidden.csv`)

| Case | Votes | Bone offset AP (mm) | Heart offset LR (mm) | Lung-size rule | Comment |
|---|---|---|---|---|---|
| LUNG1-001 | LAS | −15.2 | +9.1 | L | |
| LUNG1-002 | LAS | −26.6 | +6.8 | R | |
| LUNG1-003 | LAS | −35.9 | +3.5 | L | heart offset small |
| LUNG1-004 | LAS | −31.5 | +8.5 | L | |
| LUNG1-005 | LAS | −16.5 | +5.4 | R | |
| LUNG1-006 | LAS | −48.6 | +13.2 | L | |
| LUNG1-007 | LAS | −25.9 | +13.3 | L | no `ct.npy` in the .npy release |
| LUNG1-008 | LAS | −18.1 | +6.0 | L | |
| **LUNG1-009** | **RAS** | −37.7 | **−7.6** | R | **dissents on LR** |
| LUNG1-010 | LAS | −29.3 | **+0.3** | R | heart offset ≈ 0: the rule is effectively undecided |

**Correction of the earlier claim.** The previous report said that the four visual landmarks "agree for every hidden
case". That contradicts the numbers: the heart rule votes RAS for `LUNG1-009`, is ≈ 0 for `LUNG1-010`, and the
lung-size rule disagrees in 4 cases (002, 005, 009, 010). On LCTSC the heart-rule errors had |offset| between 0.9 and
15.3 mm, so the size of an offset does not certify it.

**Visual review (qualitative, from `figures/02_geometry/hidden_vs_train_canonical.png`):**
- `LUNG1-009`: the axial slice shows a right hilar mass or consolidation. Counted as mediastinal soft tissue, it
  explains the dissent. The descending aorta lies beside the spine on the displayed L side, and the liver lies under
  the displayed R hemidiaphragm (coronal): both are consistent with LAS.
- `LUNG1-010`: the descending aorta is on the displayed L side, consistent with LAS.

This review is not a validated rule and is not used by the check.

## 3 Decision
- **Hidden layout:** `LAS` (axis 0 increases toward the patient's left, axis 1 toward anterior, axis 2 toward
  superior).
- **Canonical layout = hidden layout `LAS`** (`config.canonical_codes`). The hidden arrays are **never re-indexed**:
  their reorientation is the identity, and `restore_to_grid` returns masks in the delivered index order.
- **LCTSC:** the native DICOM layout `vol[i=col, j=row, k=slice]` has codes `LPS` (all 60 cases). The transform to
  canonical is: permutation (0, 1, 2), flip of axis 1 (P → A).
- **Updated affine:** `A_canon = A_native · T` with T[1, 1] = −1 and T[1, 3] = n₁ − 1 (`geometry.reorient_affine`).
  This is verified by `tests/test_geometry.py::test_reorient_inverse_and_affine`, which checks that every voxel keeps
  its LPS position.
- **pixdim verdict:** the zooms are the array-axis spacings (NIfTI standard; consistent with Z and the 3.0 mm axis),
  and `pixdim.npy` equals them in all 9 cases that have both.

## 4 Five separate questions

| Aspect | Evidence | Status |
|---|---|---|
| 1. Axis **directions** (`LAS`) | Anatomical rules validated on LCTSC, corrected vote statistics, visual review | Supported; above the 10⁻³ criterion at the conservative bound (LR, SI): reported as a warning; instructor asked to confirm |
| 2. Voxel **spacing** | NIfTI zooms (pixdim[1..3] = array axes 0..2), consistent with Z and the 3.0 mm axis; `pixdim.npy` = zooms | Established (9/9) |
| 3. Voxel-**array order** | Hidden arrays are never permuted or flipped; `restore_to_grid` returns masks in the delivered index order | Established by construction (tests) |
| 4. Exact voxel **correspondence** with `ct.npy` | Array equality, identity only of 48 transforms, 0 differing voxels | **Verified** for 9/9; not verifiable for `LUNG1-007` (no `ct.npy`) |
| 5. Missing **qform/sform** | `qform_code = sform_code = 0` in all 10 headers | Cause of the uncertainty in (1); question to the instructor |

Proving (4) does **not** upgrade (1): equality shows the arrays are the same, not which way they point.

## 5 Limits of the verdict
Anatomical plausibility supports the *direction* of each axis, but it is **not proof**, and it says nothing about
exact voxel correspondence: an off-by-one shift or a sub-voxel resampling would be invisible to it. Because the masks
are computed on the delivered array in its own index order, the remaining orientation risk is a wrong axis
*direction*, which would mean the network sees mirrored anatomy at test time. Under the corrected, conservative
statistic that risk is about 2.5 × 10⁻³ for LR, and larger if errors are correlated.

Verdict: correspondence **verified**, directions **supported but not proven**. The residual direction risk affects
only what the network sees, not where the masks are written; it is reported as a warning and put to the instructor.
