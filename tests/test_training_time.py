"""Measured end-to-end time estimate: uses the epoch log, not the isolated benchmark; budget overrun detected."""

import numpy as np
import pandas as pd
import pytest

from src import training

PLAN = dict(epochs=32, iters_per_epoch=200, val_every=2, est_total_h=5.89)


def _log(n, t_tr=730.0, t_val=60.0, wall=None):
    rows = [dict(epoch=e, train_seconds=t_tr, val_seconds=t_val if (e + 1) % 2 == 0 else np.nan) for e in range(n)]
    df = pd.DataFrame(rows)
    if wall is not None:
        df["wall_end"] = 1000.0 + wall * np.arange(1, n + 1)
    return df


def test_components_sum_and_overrun():
    r = training.estimate_from_log(_log(10), PLAN, 6.0)
    assert r["projected_total_h"] == pytest.approx((32 * 730 + 16 * 60) / 3600)
    assert not r["within_budget"] and "excluded" in r["basis"]
    assert r["median_s_per_iter"] == pytest.approx(3.65)
    assert r["remaining_h"] == pytest.approx(r["projected_total_h"] * 22 / 32)


def test_wall_clock_includes_overheads():
    r = training.estimate_from_log(_log(10, wall=800.0), PLAN, 6.0)
    assert r["projected_total_h"] == pytest.approx(32 * 800 / 3600) and "wall clock" in r["basis"]
    r2 = training.estimate_from_log(_log(10), PLAN, 8.0, wall_per_epoch_s=760.0)
    assert r2["projected_total_h"] == pytest.approx(32 * 760 / 3600) and r2["within_budget"]


def test_empty_log_raises():
    with pytest.raises(ValueError):
        training.estimate_from_log(_log(0), PLAN, 6.0)


def test_check_resume_refuses_irregular_checkpoints(tmp_path):
    """A last.pt with another configuration blocks resuming; best.pt is never overwritten by a fresh start."""
    import pytest
    import torch

    from src.training import check_resume

    sel = dict(patch=[128, 128, 64], batch=2, base=16, levels=4)
    assert check_resume(tmp_path, sel, 32) == "fresh"
    torch.save({}, tmp_path / "best.pt")
    with pytest.raises(RuntimeError, match="overwrite"):
        check_resume(tmp_path, sel, 32)
    torch.save(dict(epoch=10, config=sel), tmp_path / "last.pt")
    assert check_resume(tmp_path, sel, 32) == "resume"
    other = dict(sel, patch=[64, 64, 32])
    torch.save(dict(epoch=10, config=other), tmp_path / "last.pt")
    with pytest.raises(RuntimeError, match="different configuration"):
        check_resume(tmp_path, sel, 32)
    torch.save(dict(epoch=52, config=other), tmp_path / "last.pt")
    assert check_resume(tmp_path, sel, 32) == "done"  # past the plan: nothing trained, reported


def test_check_resume_refuses_other_code_or_targets(tmp_path):
    """A last.pt written by other code or with other training targets is never resumed."""
    import pytest
    import torch

    from src.training import check_resume

    sel = dict(patch=[8, 8, 4], batch=2, base=4, levels=2)
    prov = dict(code={"src/a.py": "h1"}, targets="nearest")
    torch.save(dict(epoch=3, config=sel, **prov), tmp_path / "last.pt")
    assert check_resume(tmp_path, sel, 10, prov) == "resume"
    for other in (dict(prov, code={"src/a.py": "h2"}), dict(prov, targets="linear_threshold")):
        with pytest.raises(RuntimeError, match="different configuration"):
            check_resume(tmp_path, sel, 10, other)
