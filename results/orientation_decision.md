# Orientation decision (gate G3) — verdict: **PROVISIONAL**, approved (`APPROVAL-G3`)

Evidence comes from `results/gates/gate_G3_full.csv`, `results/tables/canonical_codes.json`,
`results/tables/landmark_validation_lctsc_full.csv`, `results/tables/landmark_hidden.csv` and
`figures/orientation/hidden_vs_train_canonical*.png`. Decisions: `D-G3-ATTEMPT1`, `D-ORIENT`.

## 1 What the hidden release provides
- `dataset/hidden_test_nifti/LUNG1-xxx/CT.nii.gz`, 10/10 cases with a CT. `LUNG1-007` is present in this release.
- Array shape (512, 512, Z) with Z = 88–134; int16; HU exactly in [−1024, 1000].
- NIfTI `qform_code = sform_code = 0`. The header therefore carries **no orientation**. `nibabel.aff2axcodes` would
  return its fallback affine ("LAS"), which is **not evidence**.
- Zooms (0.977, 0.977, 3.0) mm or (0.9766, 0.9766, 3.0) mm. By the NIfTI-1 standard, pixdim[1..3] are the spacings of
  array axes 0..2, so the spacing is already in array-axis order.
- Consistency check: axis 2 has the 3.0 mm spacing and 88–134 elements (PASS).
- The primary evidence route (NIfTI vs `ct.npy` comparison) is **NOT_RUN**: no `ct.npy` exists in this release. Masks are
  produced on the NIfTI voxel array exactly as `nibabel` loads it (`np.asanyarray(img.dataobj)`, identity index order).

## 2 Independent anatomical verification (input-only rules, validated on LCTSC)

| Rule (`data_analysis.landmark_orientation`) | Correct on 60 LCTSC CTs (known DICOM orientation) |
|---|---|
| LR vs AP axis: chest wider than deep | 60/60 |
| AP sign: bone centroid posterior | 59/60 |
| LR sign: heart (mediastinal soft tissue) on the patient's left — primary | 55/60 |
| LR sign: right lung larger — auxiliary, reported only | 45/60 |
| SI sign: lung-volume centroid in the inferior half | 56/60 |

A first attempt used the auxiliary LR rule as the primary one. With a "unanimous" criterion the gate failed, and the
failure is recorded as `D-G3-ATTEMPT1`. The criterion was then fixed *before* re-running: each rule must be ≥ 85 %
accurate on LCTSC, and the per-axis majority over the 10 hidden cases must have a binomial probability of being wrong
< 10⁻³.

Hidden-test votes: `LAS` in 9/10 cases. `LUNG1-009` dissents on the LR sign only (heart offset −7.6 mm), consistent
with the measured 8 % LR-rule error rate.

| Axis | Majority | Votes | Rule error (LCTSC) | P(majority wrong) |
|---|---|---|---|---|
| 0 | L | 9/10 | 0.083 | 1.8 × 10⁻⁹ |
| 1 | A | 10/10 | 0.017 | 1.7 × 10⁻¹⁸ |
| 2 | S | 10/10 | 0.067 | 1.7 × 10⁻¹² |

Visual review in `figures/orientation/hidden_vs_train_canonical*.png`, which shows a training case and all 10 hidden
cases displayed with the codes `LAS`:
- vertebral body and couch posterior;
- heart predominantly on the patient's left;
- liver dome under the right hemidiaphragm;
- apices superior.

All four landmarks agree for every hidden case. The student reviewed the figure (`APPROVAL-G3`).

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
- **pixdim verdict:** the zooms are the array-axis spacings (NIfTI standard; consistent with Z and the 3.0 mm axis).

## 4 Limits of the verdict
Anatomical plausibility establishes the *direction* of each axis with very high confidence. It is **not proof of
exact voxel correspondence**: an off-by-one shift or a sub-voxel resampling would be invisible to it. Because the masks
are computed on the delivered array in its own index order, the only orientation risk left is a wrong axis direction,
and the binomial analysis above bounds that risk. Verdict: **PROVISIONAL**, explicitly approved by the student.
