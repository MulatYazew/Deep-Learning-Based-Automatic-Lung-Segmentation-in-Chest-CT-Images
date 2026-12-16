"""Metric conventions and known-answer tests (assignment worked example, empty rules, distances with anisotropy)."""
import numpy as np
import pytest

from src import metrics


def test_worked_example_mean_vs_pooled():
    A = np.zeros((10, 10, 10), bool); A[:5, :4, :5] = True            # patient A: 100 voxels, perfect
    B = np.zeros((10, 10, 10), bool); B[0, :2, :5] = True              # patient B: 10 voxels, prediction empty
    mean = (metrics.dice_binary(A, A) + metrics.dice_binary(np.zeros_like(B), B)) / 2
    assert mean == pytest.approx(0.5)
    pooled = 2 * (100 + 0) / ((100 + 0) + (100 + 10))
    assert pooled == pytest.approx(200 / 210)                          # ≈ 0.952 — hides the failure


def test_empty_rules():
    E = np.zeros((5, 5, 5), bool); F = np.ones((5, 5, 5), bool)
    assert metrics.dice_binary(E, E) == 1.0
    assert metrics.dice_binary(E, F) == 0.0 and metrics.dice_binary(F, E) == 0.0


def test_undefined_is_nan_with_reason():
    E = np.zeros((5, 5, 5), bool)
    m = metrics.seg_metrics(E, E, (1, 1, 1))
    assert np.isnan(m["sensitivity"]) and np.isnan(m["precision"]) and np.isnan(m["vs"]) and np.isnan(m["hd95_mm"])
    assert "sens_undef" in m["flags"] and "distance_undef" in m["flags"]


def test_half_overlap():
    P = np.zeros((30, 10, 10), bool); P[0:10] = True
    G = np.zeros((30, 10, 10), bool); G[5:15] = True
    assert metrics.dice_binary(P, G) == pytest.approx(0.5)


@pytest.mark.parametrize("ax", [0, 1, 2])
def test_shifted_cube_hausdorff_anisotropic(ax):
    sp = (0.7, 1.3, 2.5)
    P = np.zeros((40, 40, 40), bool); P[10:22, 10:22, 10:22] = True
    G = np.roll(P, 3, axis=ax)
    m = metrics.seg_metrics(P, G, sp)
    assert m["hd_mm"] == pytest.approx(3 * sp[ax])
    assert m["hd95_mm"] <= 3 * sp[ax] + 1e-9


def test_concentric_spheres():
    sp = (1.0, 1.0, 2.0)
    zz, yy, xx = np.meshgrid(*[np.arange(n) * s for n, s in zip((80, 80, 40), sp)], indexing="ij")
    r = np.sqrt((zz - 40) ** 2 + (yy - 40) ** 2 + (xx - 40) ** 2)
    m = metrics.seg_metrics(r <= 20, r <= 26, sp)
    diag = float(np.linalg.norm(sp))
    assert abs(m["hd95_mm"] - 6) <= diag and abs(m["assd_mm"] - 6) <= diag


def test_reliability_perfect():
    s = np.repeat(np.linspace(0.05, 0.95, 10), 1000)
    y = (np.random.default_rng(0).random(s.size) < s).astype(float)
    assert metrics.reliability(s, y)["ece"] < 0.03


def test_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(0.95, 0.02, 9)
    lo, hi = metrics.bootstrap_ci(x, 2000)
    assert lo < x.mean() < hi
