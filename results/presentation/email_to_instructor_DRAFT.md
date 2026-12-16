# DRAFT — not sent. The student decides whether and when to send it.

**To:** Ian Postuma
**Subject:** LCTSC lung segmentation project: questions about the hidden test release

Dear Dr Postuma,

I am finishing the LCTSC lung-segmentation project and have a few questions about the hidden test set. Until I hear
from you, I have applied the defaults described below and documented them in my notebook.

1. **Orientation of the hidden arrays.** The NIfTI release (`hidden_test_set_nifti`) has `qform_code = sform_code = 0`,
   so its header does not encode the anatomical direction of the array axes. I established the directions from
   anatomy instead, using rules that I validated on all 60 LCTSC CTs (where DICOM gives the true orientation). I then
   predict directly on the delivered index grid. Could you confirm the orientation codes of the delivered arrays,
   and that `ct.npy` is exactly the NIfTI voxel array (same axis order, `pixdim` in array-axis order)?
2. **Patient disjointness.** The hidden cases are `LUNG1-001…010` (NSCLC-Radiomics, MAASTRO). LCTSC also contains
   MAASTRO data. The assignment asks to verify disjointness when there is no source-case mapping: can you confirm that
   none of the hidden patients is also an LCTSC patient?
3. **HU clipping.** Every hidden CT ranges exactly from −1024 to +1000 HU. I assumed this clipping is intentional and
   apply the same clip to the training inputs. Is that correct?
4. **Annotation convention.** Does the hidden reference follow the LCTSC lung convention (e.g. treatment of tumour,
   collapsed lung, trachea and main bronchi)? I follow LCTSC and discuss any difference as a limitation.
5. **Use of `LCTSC-Test-*` cases.** I treated the 36 `LCTSC-Train-*` cases as the designated training cases (27 train /
   9 validation) and used the 24 `LCTSC-Test-*` cases only as an internal test, evaluated once after freezing the
   recipe. Is that the intended interpretation?

Kind regards,
[student name]
