"""Quality-check names and their CSV files."""

import pandas as pd
import pytest

from src import utils


def test_unknown_check_name_is_refused(tmp_cfg):
    with pytest.raises(KeyError):
        utils.gate(tmp_cfg, "G0")


def test_check_file_is_named_after_the_check(tmp_cfg):
    d = tmp_cfg.path("quality_checks")
    d.mkdir(parents=True)
    pd.DataFrame([dict(check="x", critical=True, status="PASS")]).to_csv(d / "data_audit_full.csv", index=False)
    assert utils.gate_passed(tmp_cfg, "data_audit")
    assert not utils.gate_passed(tmp_cfg, "ct_reconstruction")
