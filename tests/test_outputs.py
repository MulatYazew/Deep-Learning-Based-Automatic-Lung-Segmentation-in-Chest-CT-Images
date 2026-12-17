"""After a smoke run, every configured output location exists and smoke figures stay out of figures/."""

from pathlib import Path

import pandas as pd
import pytest

from config.config import load_config

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "01_data",
    "02_geometry",
    "03_preprocessing",
    "04_augmentation",
    "05_model",
    "06_training",
    "07_validation",
    "09_hidden_test",
)
OUTPUT_DIRS = (
    "work",
    "cache",
    "checkpoints",
    "logs",
    "smoke_masks",
    "results",
    "tables",
    "quality_checks",
    "run_status",
)


def _last_smoke_run():
    runs = sorted((ROOT / "results" / "run_status").glob("*_smoke_*.csv"), key=lambda p: p.stat().st_mtime)
    if not runs:
        pytest.skip("no smoke run recorded in results/run_status")
    return pd.read_csv(runs[-1])


def test_configured_output_dirs_exist_after_smoke_run():
    _last_smoke_run()
    cfg = load_config(ROOT, {"mode": "smoke"})
    missing = [name for name in OUTPUT_DIRS if not cfg.path(name).is_dir()]
    assert not missing, f"configured output directories missing after a smoke run: {missing}"


def test_smoke_run_executed_every_stage_without_failure():
    rs = _last_smoke_run()
    assert not (rs.status == "FAILED").any(), rs[rs.status == "FAILED"][["section", "detail"]].to_string()


def test_smoke_figures_written_per_stage_and_not_in_figures():
    _last_smoke_run()
    smoke = ROOT / "work" / "smoke" / "figures"
    empty = [s for s in STAGES if not list((smoke / s).glob("*.png"))]
    assert not empty, f"no smoke figure in stage folders {empty}"
    leaked = list((ROOT / "figures").rglob("*smoke*"))
    assert not leaked, f"smoke figures inside figures/: {leaked}"
