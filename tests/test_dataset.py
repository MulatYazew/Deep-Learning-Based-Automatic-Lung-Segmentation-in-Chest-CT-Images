"""Split integrity (no overlap, all sites, determinism) and the internal-test guard with its access log."""
import pandas as pd
import pytest

from src import dataset

PIDS = [f"LCTSC-Train-S{s}-{i:03d}" for s in (1, 2, 3) for i in range(1, 13)] + \
       [f"LCTSC-Test-S{s}-{i}" for s in (1, 2, 3) for i in (101, 102, 103, 104, 201, 202, 203, 204)]


def test_split_properties():
    sp = dataset.make_split(PIDS, 20261216)
    chk = dataset.check_split(sp)
    assert chk["overlap"] == 0 and chk["all_sites"]
    assert chk["sizes"] == [27, 9, 24] and chk["val_per_site"] == [3, 3, 3]


def test_split_deterministic():
    assert dataset.make_split(PIDS, 7) == dataset.make_split(PIDS[::-1], 7)


def test_approved_split_reproduced():
    """The split approved by the student (APPROVAL-G5) is what the code produces with the frozen seed."""
    sp = dataset.make_split(PIDS, 20261216)
    assert sp["validation"] == ["LCTSC-Train-S1-003", "LCTSC-Train-S1-006", "LCTSC-Train-S1-011",
                                "LCTSC-Train-S2-005", "LCTSC-Train-S2-007", "LCTSC-Train-S2-010",
                                "LCTSC-Train-S3-003", "LCTSC-Train-S3-008", "LCTSC-Train-S3-011"]


def test_guard_raises_before_freezing_and_logs(tmp_cfg):
    with pytest.raises(PermissionError):
        dataset.guard_internal_test(tmp_cfg, "LCTSC-Test-S1-101", "eval")
    with pytest.raises(PermissionError):
        dataset.guard_internal_test(tmp_cfg, "LCTSC-Test-S1-101", "train")
    dataset.guard_internal_test(tmp_cfg, "LCTSC-Test-S1-101", "qc")      # data-prep QC allowed, logged
    dataset.guard_internal_test(tmp_cfg, "LCTSC-Train-S1-001", "train")  # development: not logged
    log = pd.read_csv(dataset.access_log_path(tmp_cfg))
    assert list(log.purpose) == ["eval", "train", "qc"] and not log.recipe_frozen.any()


def test_guard_allows_after_freezing(tmp_cfg):
    tmp_cfg.path("frozen_recipe").write_text("{}")
    dataset.guard_internal_test(tmp_cfg, "LCTSC-Test-S1-101", "eval")
    assert pd.read_csv(dataset.access_log_path(tmp_cfg)).recipe_frozen.all()
