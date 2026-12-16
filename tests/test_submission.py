"""Submission contract: validator detects wrong shape/dtype/values/NaN/extra axes, missing files and modified CTs;
export refuses without recipe or approval; staging never targets the hidden folders. Uses a temporary fake hidden
directory — the real hidden-test folders are never touched."""
import json

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from src import inference, utils

SHAPE = (16, 12, 5)


@pytest.mark.parametrize("bad,expect", [
    (np.zeros((16, 12, 4), np.uint8), "shape"),
    (np.zeros(SHAPE, np.int64), "dtype"),
    (np.full(SHAPE, 2, np.uint8), "values"),
    (np.full(SHAPE, np.nan, np.float32), "non-finite"),
    (np.zeros((1, *SHAPE), np.uint8), "ndim"),
])
def test_validate_mask_array_detects(bad, expect):
    errs = inference.validate_mask_array(bad, SHAPE)
    assert any(expect in e for e in errs), errs


def test_validate_mask_array_ok():
    m = np.zeros(SHAPE, np.uint8); m[2:5, 2:5, 1:3] = 1
    assert inference.validate_mask_array(m, SHAPE) == []


def _fake_hidden(tmp_cfg, n=2):
    hid = tmp_cfg.path("hidden_dir")
    hashes = {}
    for i in range(n):
        p = hid / f"LUNG1-00{i + 1}"; p.mkdir(parents=True)
        nib.save(nib.Nifti1Image(np.zeros(SHAPE, np.int16), np.eye(4)), str(p / tmp_cfg.hidden_ct_name))
        hashes[p.name] = utils.sha256_file(p / tmp_cfg.hidden_ct_name)
    inference.hashes_path(tmp_cfg).write_text(json.dumps(hashes))
    return hid


def test_validator_on_folders(tmp_cfg):
    hid = _fake_hidden(tmp_cfg, 3)
    m = np.zeros(SHAPE, np.uint8); m[1:4, 1:4, 1:3] = 1
    np.save(hid / "LUNG1-001" / "lung_mask.npy", m)                               # good
    np.save(hid / "LUNG1-002" / "lung_mask.npy", m.astype(np.float32))           # wrong dtype
    audit = inference.validate_submission(tmp_cfg).set_index("patient")         # LUNG1-003: missing mask
    assert audit.loc["LUNG1-001", "status"] == "PASS"
    assert audit.loc["LUNG1-002", "status"] == "FAIL"
    assert audit.loc["LUNG1-003", "status"] == "FAIL" and audit.loc["LUNG1-003", "n_mask_files"] == 0
    # modified CT is detected
    nib.save(nib.Nifti1Image(np.ones(SHAPE, np.int16), np.eye(4)), str(hid / "LUNG1-001" / tmp_cfg.hidden_ct_name))
    assert inference.validate_submission(tmp_cfg).set_index("patient").loc["LUNG1-001", "status"] == "FAIL"
    assert not inference.verify_hidden_hashes(tmp_cfg)[0]


def test_export_refuses_without_recipe_or_approval(tmp_cfg, tmp_path):
    _fake_hidden(tmp_cfg)
    staged = tmp_path / "staged"
    with pytest.raises(PermissionError, match="frozen_recipe"):
        inference.export_masks(tmp_cfg, staged)
    tmp_cfg.path("frozen_recipe").write_text("{}")
    with pytest.raises(PermissionError, match="APPROVAL"):
        inference.export_masks(tmp_cfg, staged)
    utils.log_decision(tmp_cfg, inference.APPROVAL_KEY, 7, "q", "a", "e", "s", "j", status="frozen")
    (staged / "LUNG1-001").mkdir(parents=True)
    np.save(staged / "LUNG1-001" / "lung_mask.npy", np.zeros(SHAPE, np.uint8))
    assert inference.export_masks(tmp_cfg, staged) == ["LUNG1-001"]


def test_staging_never_targets_hidden_folders(tmp_cfg):
    hid = _fake_hidden(tmp_cfg)
    with pytest.raises(AssertionError):
        inference.stage_predictions(tmp_cfg, None, {}, tmp_cfg, "cpu", hid)
    with pytest.raises(AssertionError):
        inference.stage_predictions(tmp_cfg, None, {}, tmp_cfg, "cpu", hid / "LUNG1-001")
    assert tmp_cfg.predictions.startswith("results/")
