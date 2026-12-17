"""Submission contract: the validator detects wrong shape/dtype/values/NaN/extra axes, extra or missing files, modified
CTs (copies and originals) and stale load-time records, and reports an empty prediction as WARN; export builds a COPY of
the ct.npy release with lung_mask.npy (NIfTI-only cases get NOTE.txt) and refuses without a validated recipe, records or
unchanged hashes; staging never targets either hidden release. Uses temporary fake releases: the real hidden-test
folders are never touched."""

import json

import nibabel as nib
import numpy as np
import pytest

from src import inference, utils

SHAPE = (16, 12, 5)


@pytest.mark.parametrize(
    "bad,expect",
    [
        (np.zeros((16, 12, 4), np.uint8), "shape"),
        (np.zeros(SHAPE, np.int64), "dtype"),
        (np.full(SHAPE, 2, np.uint8), "values"),
        (np.full(SHAPE, np.nan, np.float32), "non-finite"),
        (np.zeros((1, *SHAPE), np.uint8), "ndim"),
    ],
)
def test_validate_mask_array_detects(bad, expect):
    errs = inference.validate_mask_array(bad, SHAPE)
    assert any(expect in e for e in errs), errs


def test_validate_mask_array_ok():
    m = np.zeros(SHAPE, np.uint8)
    m[2:5, 2:5, 1:3] = 1
    assert inference.validate_mask_array(m, SHAPE) == []


def _fake_hidden(tmp_cfg, n=2, npy_missing=()):
    """Temporary copies of BOTH releases: NIfTI CT.nii.gz and the assignment's ct.npy (float64, Fortran) + pixdim.npy.
    Patients in ``npy_missing`` get pixdim.npy but no ct.npy (like LUNG1-007). Records first-inventory hashes."""
    hid, npy = tmp_cfg.path("hidden_dir"), tmp_cfg.path("hidden_npy_dir")
    hashes = {}
    a = np.zeros(SHAPE, np.int16)
    for i in range(n):
        pid = f"LUNG1-00{i + 1}"
        (hid / pid).mkdir(parents=True)
        (npy / pid).mkdir(parents=True)
        nib.save(nib.Nifti1Image(a, np.eye(4)), str(hid / pid / tmp_cfg.hidden_ct_name))
        hashes[pid] = utils.sha256_file(hid / pid / tmp_cfg.hidden_ct_name)
        np.save(npy / pid / tmp_cfg.hidden_npy_pixdim, np.array([1.0, 1.0, 3.0]))
        if pid not in npy_missing:
            np.save(npy / pid / tmp_cfg.hidden_npy_ct, np.asfortranarray(a.astype(np.float64)))
    inference.hashes_path(tmp_cfg).write_text(json.dumps(hashes))
    inference.npy_hashes_path(tmp_cfg).write_text(json.dumps(inference.npy_release_hashes(tmp_cfg)))
    return hid, npy


def _records(tmp_cfg):
    """Load-time records as stage_predictions writes them (identity GridMapping, hashes of the current sources)."""
    rec = {}
    for pid in inference.expected_patients(tmp_cfg)[0]:
        src = inference.source_record(tmp_cfg, pid)
        rec[pid] = dict(
            source_record=src,
            grid_mapping=dict(src_codes=["L", "A", "S"], dst_codes=["L", "A", "S"], orig_shape=src["shape"]),
        )
    inference.records_path(tmp_cfg).write_text(json.dumps(rec))


def _mark_validated(tmp_cfg, all_ok=True):
    """A recipe-validation result for the current (dummy) recipe file, as validate_recipe writes it."""
    f = inference.recipe_validation_path(tmp_cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    rec = utils.sha256_file(tmp_cfg.path("frozen_recipe"))
    f.write_text(json.dumps(dict(recipe_sha256=rec, all_ok=all_ok, checks=[dict(check="x", ok=str(all_ok))])))


def _approve(tmp_cfg):
    tmp_cfg.path("frozen_recipe").write_text("{}")
    _mark_validated(tmp_cfg)
    _records(tmp_cfg)


def _stage(tmp_path, pids, mask):
    staged = tmp_path / "staged"
    for pid in pids:
        (staged / pid).mkdir(parents=True, exist_ok=True)
        np.save(staged / pid / "lung_mask.npy", mask)
    return staged


def test_submission_copy_and_validator(tmp_cfg, tmp_path):
    hid, npy = _fake_hidden(tmp_cfg, 3, npy_missing=("LUNG1-003",))
    before = inference.npy_release_hashes(tmp_cfg)
    m = np.zeros(SHAPE, np.uint8)
    m[1:4, 1:4, 1:3] = 1
    _approve(tmp_cfg)
    written = inference.export_masks(tmp_cfg, _stage(tmp_path, ["LUNG1-001", "LUNG1-002", "LUNG1-003"], m))
    assert written == ["LUNG1-001", "LUNG1-002", "LUNG1-003"]
    sub = tmp_cfg.path("submission_dir")
    assert sorted(x.name for x in (sub / "LUNG1-001").iterdir()) == ["ct.npy", "lung_mask.npy", "pixdim.npy"]
    assert not list(hid.rglob("lung_mask.npy")) and not list(npy.rglob("lung_mask.npy"))  # originals untouched
    assert inference.npy_release_hashes(tmp_cfg) == before
    audit = inference.validate_submission(tmp_cfg).set_index("patient")
    assert (audit.status == "PASS").all(), audit.to_string()
    assert audit.loc["LUNG1-003", "source"] == inference.NIFTI_NOTE and audit.loc["LUNG1-001", "source"] == "npy"
    assert sorted(x.name for x in (sub / "LUNG1-003").iterdir()) == ["NOTE.txt", "lung_mask.npy", "pixdim.npy"]
    assert "NOT verified for this case" in (sub / "LUNG1-003" / "NOTE.txt").read_text()
    # wrong dtype, an extra mask file, a modified ct.npy copy and a missing folder are all detected
    np.save(sub / "LUNG1-001" / "lung_mask.npy", m.astype(np.float32))
    np.save(sub / "LUNG1-002" / "extra_mask.npy", m)
    import shutil

    shutil.rmtree(sub / "LUNG1-003")
    audit = inference.validate_submission(tmp_cfg).set_index("patient")
    assert (audit.status == "FAIL").all()
    np.save(sub / "LUNG1-001" / "lung_mask.npy", m)
    (sub / "LUNG1-002" / "extra_mask.npy").unlink()
    np.save(sub / "LUNG1-002" / "ct.npy", np.ones(SHAPE))
    audit = inference.validate_submission(tmp_cfg).set_index("patient")
    assert audit.loc["LUNG1-001", "status"] == "PASS" and audit.loc["LUNG1-002", "status"] == "FAIL"
    (sub / "LUNG1-999").mkdir()  # folder not in the release
    assert inference.validate_submission(tmp_cfg).set_index("patient").loc["LUNG1-999", "status"].startswith("FAIL")


def test_validator_detects_modified_original(tmp_cfg, tmp_path):
    hid, npy = _fake_hidden(tmp_cfg, 1)
    _approve(tmp_cfg)
    m = np.zeros(SHAPE, np.uint8)
    m[1:4, 1:4, 1:3] = 1
    inference.export_masks(tmp_cfg, _stage(tmp_path, ["LUNG1-001"], m))
    np.save(npy / "LUNG1-001" / "ct.npy", np.ones(SHAPE))  # simulate a modified input
    assert not inference.verify_hidden_hashes(tmp_cfg)[0]
    assert inference.validate_submission(tmp_cfg).set_index("patient").loc["LUNG1-001", "status"] == "FAIL"
    with pytest.raises(PermissionError, match="hashes"):
        inference.export_masks(tmp_cfg, _stage(tmp_path, ["LUNG1-001"], m))


def test_export_refuses_without_validated_recipe(tmp_cfg, tmp_path):
    _fake_hidden(tmp_cfg)
    m = np.zeros(SHAPE, np.uint8)
    m[1:3, 1:3, 1:3] = 1
    staged = _stage(tmp_path, ["LUNG1-001", "LUNG1-002"], m)
    with pytest.raises(PermissionError, match="frozen_recipe"):
        inference.export_masks(tmp_cfg, staged)
    tmp_cfg.path("frozen_recipe").write_text("{}")
    with pytest.raises(PermissionError, match="not been validated"):
        inference.export_masks(tmp_cfg, staged)
    _mark_validated(tmp_cfg, all_ok=False)
    with pytest.raises(PermissionError, match="validation failed"):
        inference.export_masks(tmp_cfg, staged)
    _mark_validated(tmp_cfg)
    tmp_cfg.path("frozen_recipe").write_text('{"changed": 1}')
    with pytest.raises(PermissionError, match="changed after"):
        inference.export_masks(tmp_cfg, staged)
    _mark_validated(tmp_cfg)
    with pytest.raises(ValueError, match="no load-time record"):
        inference.export_masks(tmp_cfg, staged)
    _records(tmp_cfg)
    assert inference.export_masks(tmp_cfg, staged) == ["LUNG1-001", "LUNG1-002"]


@pytest.mark.parametrize(
    "bad,expect",
    [
        (None, "no staged mask"),  # a missing prediction
        (np.zeros((16, 12, 4), np.uint8), "shape"),  # wrong dimensions
        (np.ones(SHAPE, np.float32), "dtype"),  # wrong dtype
        (np.full(SHAPE, 2, np.uint8), "values"),  # non-binary
        (np.ones((1, *SHAPE), np.uint8), "ndim"),  # extra axis
    ],
)
def test_export_fails_closed_nothing_written(tmp_cfg, tmp_path, bad, expect):
    _fake_hidden(tmp_cfg, 3)
    _approve(tmp_cfg)
    good = np.zeros(SHAPE, np.uint8)
    good[1:3, 1:3, 1:3] = 1
    staged = _stage(tmp_path, ["LUNG1-001", "LUNG1-002"], good)
    if bad is not None:
        _stage(tmp_path, ["LUNG1-003"], bad)
    with pytest.raises(ValueError, match=expect):
        inference.export_masks(tmp_cfg, staged)
    assert not tmp_cfg.path("submission_dir").exists()  # no partial submission


def test_export_never_overwrites(tmp_cfg, tmp_path):
    _fake_hidden(tmp_cfg, 1)
    _approve(tmp_cfg)
    m = np.zeros(SHAPE, np.uint8)
    m[1:3, 1:3, 1:3] = 1
    staged = _stage(tmp_path, ["LUNG1-001"], m)
    inference.export_masks(tmp_cfg, staged)
    with pytest.raises(FileExistsError):
        inference.export_masks(tmp_cfg, staged)


def test_staging_never_targets_hidden_folders(tmp_cfg):
    hid, npy = _fake_hidden(tmp_cfg)
    for target in (hid, hid / "LUNG1-001", npy, npy / "LUNG1-002"):
        with pytest.raises(AssertionError):
            inference.stage_predictions(tmp_cfg, None, {}, tmp_cfg, "cpu", target)
    assert tmp_cfg.predictions.startswith("results/") and tmp_cfg.submission_dir.startswith("results/")


def test_empty_prediction_is_exported_and_warned(tmp_cfg, tmp_path):
    """An empty mask is a valid binary mask: exported unchanged, reported as WARN (never filled in)."""
    _fake_hidden(tmp_cfg, 1)
    _approve(tmp_cfg)
    inference.export_masks(tmp_cfg, _stage(tmp_path, ["LUNG1-001"], np.zeros(SHAPE, np.uint8)))
    audit = inference.validate_submission(tmp_cfg).set_index("patient")
    assert audit.loc["LUNG1-001", "status"] == "WARN" and "empty" in audit.loc["LUNG1-001", "detail"]
    assert np.load(tmp_cfg.path("submission_dir") / "LUNG1-001" / "lung_mask.npy").sum() == 0


def test_stale_record_is_detected(tmp_cfg, tmp_path):
    """If the source array differs from the one recorded at inference, export refuses and the validator fails."""
    _fake_hidden(tmp_cfg, 1)
    _approve(tmp_cfg)
    rec = json.loads(inference.records_path(tmp_cfg).read_text())
    rec["LUNG1-001"]["source_record"]["array_sha256"] = "0" * 64
    inference.records_path(tmp_cfg).write_text(json.dumps(rec))
    m = np.zeros(SHAPE, np.uint8)
    m[1:3, 1:3, 1:3] = 1
    with pytest.raises(ValueError, match="source array changed"):
        inference.export_masks(tmp_cfg, _stage(tmp_path, ["LUNG1-001"], m))


def test_source_record_for_nifti_only_case(tmp_cfg):
    _fake_hidden(tmp_cfg, 2, npy_missing=("LUNG1-002",))
    r1, r2 = inference.source_record(tmp_cfg, "LUNG1-001"), inference.source_record(tmp_cfg, "LUNG1-002")
    assert r1["source"] == "npy" and r2["source"] == inference.NIFTI_NOTE
    assert r1["array_sha256"] == r2["array_sha256"]  # same voxels → same array hash across releases
    assert r2["shape"] == list(SHAPE) and "qform_code" in r2 and r2["pixdim_npy_mm"] == [1.0, 1.0, 3.0]


def test_validate_recipe_detects_irregularities(tmp_cfg, tmp_path, monkeypatch):
    """The automatic recipe validation accepts a consistent recipe and flags a wrong patch, a threshold that does not
    follow the pre-registered rule, and training targets that differ from the configuration."""
    import pandas as pd
    import torch

    monkeypatch.setattr(utils, "module_hashes", lambda root: {"m": "h"})
    ck = tmp_path / "best.pt"
    torch.save(
        dict(
            model={},
            epoch=3,
            val_dice_mean=0.9,
            config=dict(patch=[8, 8, 4], base=4, levels=2),
            code={"m": "h"},
            targets="nearest",
        ),
        ck,
    )
    sweep = pd.DataFrame(
        [
            dict(threshold=t, postprocess=r, mean_dice=d)
            for t, r, d in [
                (0.5, "none", 0.95),
                (0.5, "size_filter", 0.951),
                (0.5, "keep_2", 0.952),
                (0.4, "none", 0.9505),
                (0.4, "size_filter", 0.95),
                (0.4, "keep_2", 0.95),
            ]
        ]
    )
    rec = dict(
        checkpoint_sha256=utils.sha256_file(ck),
        model=dict(patch=[8, 8, 4], base=4, levels=2),
        threshold=0.5,
        postprocess="size_filter",
        module_hashes={"m": "h"},
        frozen_at="2026-12-17T10:00:00",
        config=dict(label_interp="nearest"),
    )
    tmp_cfg.path("frozen_recipe").write_text(json.dumps(rec))
    assert inference.validate_recipe(tmp_cfg, ck, sweep).ok.all()
    assert inference.recipe_validated(tmp_cfg)[0]
    bad = dict(
        rec, model=dict(patch=[4, 4, 2], base=4, levels=2), threshold=0.4, config=dict(label_interp="linear_threshold")
    )
    tmp_cfg.path("frozen_recipe").write_text(json.dumps(bad))
    df = inference.validate_recipe(tmp_cfg, ck, sweep).set_index("check")
    failed = set(df.index[~df.ok])
    assert failed == {
        "patch equals the trained patch",
        "threshold follows the pre-registered rule",
        "training targets equal the configuration",
    }, failed
    assert not inference.recipe_validated(tmp_cfg)[0]
