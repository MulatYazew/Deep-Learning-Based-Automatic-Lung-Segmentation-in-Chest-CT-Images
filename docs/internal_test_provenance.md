# Provenance of the internal test set

The internal test set is the 24 `LCTSC-Test-*` patients. No model was trained, selected or evaluated on them before
the recipe was frozen. Their data were nevertheless read during data preparation, so the internal-test result is an
estimate on patients unseen by the model, but not on data nobody looked at. This file lists every known access and
judges its possible influence on the reported numbers.

The record is `results/tables/internal_test_access_log.csv`: one row per access, with run, patient, purpose, whether
the recipe was frozen, whether data were handed out (`allowed`) and the reason. One access happened outside that log
and is listed separately below.

## Accesses before freezing

| When (2026-12-16) | Runs | Data read | Purpose | Possible influence |
|---|---|---|---|---|
| 16:01–16:04 | `p3_full_v2`, `v3`, `v4` | CT image and lung labels | Validating the orientation rules on 60 CTs with known DICOM orientation; QC gallery; crop safety (does the body crop ever cut lung?) | The rules and the crop margin were checked, not tuned, on all 60 patients. Rule accuracy decided only whether the hidden orientation could be accepted. The crop rule (−500 HU, 10 mm) was fixed beforehand and cuts no lung in any patient. No model parameter depends on these reads. |
| 17:02–17:05 | `full_20261216_1701` | CT image and lung labels | The same checks, re-run in the full pipeline before training | Same as above |
| within the rows above | the same runs | CT and RTSTRUCT of the `rt_utils` comparison patients (including `LCTSC-Test-S1-101`) | Comparing the own rasterisation with `rt_utils` | Agreement check only; the rasterisation was not changed |
| 17:00, 17:06, 17:34 | `smoke_01`, `full_20261216_1701`, `smoke_02` | nothing (refused) | Self-test: the guard must refuse an evaluation request before freezing | None. These rows are logged with `allowed = False`. |
| 22:17–22:19 | forensic audit, outside the pipeline (not in the access log) | CT image only, no labels, all 60 LCTSC patients | Exact-duplicate search: does any hidden slice occur bit-identically in LCTSC? | None on the model: the result (no duplicates) concerns the hidden set only. It is disclosed here because it bypassed the log. |

Training (from 17:31) used the 27 training patients only. Checkpoint selection, the threshold and the
post-processing used the 9 validation patients only. The G7 quality check verifies from the log that every allowed
model access to an internal-test patient happened after freezing, and that exactly one evaluation run exists.

## Assessment

- **Model fitting:** no influence. No internal-test voxel entered a gradient step or a selection.
- **Pipeline design:** small, indirect influence. Seeing the full cohort in the QC gallery and in the
  orientation-rule table could have shaped design choices made afterwards, such as the decision to replace an
  orientation rule that failed on 15 of the 60 CTs. That rule concerns the hidden set's orientation, not the
  segmentation, so its effect on the internal-test Dice is expected to be negligible. It cannot be ruled out formally.
- **Reporting:** the internal-test number is therefore called *evaluated once after freezing*, never *untouched*.
