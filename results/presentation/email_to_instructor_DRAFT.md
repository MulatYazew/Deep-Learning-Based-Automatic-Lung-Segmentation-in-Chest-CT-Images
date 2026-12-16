# Draft, not sent. The author decides whether and when to send it.

**To:** Ian Postuma
**Subject:** LCTSC lung segmentation: five questions on the hidden test

Dear Dr Postuma,

I am submitting the lung-segmentation project and would be grateful for answers to five questions.

1. **Axis directions.** The NIfTI headers have no orientation codes. I inferred `LAS` from anatomy and predict on the
   delivered index order. Is `LAS` correct?
2. **Disjointness.** NSCLC-Radiomics comes from MAASTRO, and one LCTSC data author is affiliated with MAASTRO. I found no
   bit-identical slices between the two collections. Are the hidden patients absent from LCTSC?
3. **LUNG1-007.** Its folder has no `ct.npy`. I predicted from `CT.nii.gz` (identical to `ct.npy` in the other nine
   cases) and added a note. Is that acceptable?
4. **Training targets.** I resampled the training masks by linear interpolation plus a 0.5 threshold rather than
   nearest neighbour. The measured difference is small (round-trip Dice 0.988 vs 0.987). Is this deviation
   acceptable, given that it is documented?
5. **Internal test.** Before freezing, the LCTSC-Test images and labels were read for quality checks, never for
   training or selection. Would you still accept that result as the internal test estimate?

Kind regards,
[author name]
