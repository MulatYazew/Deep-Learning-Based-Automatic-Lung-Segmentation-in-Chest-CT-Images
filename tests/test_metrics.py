"""Metric conventions and known-answer tests (assignment worked example, empty rules, distances with anisotropy)."""

import numpy as np
import pytest

from src import metrics


def test_worked_example_mean_vs_pooled():
    A = np.zeros((10, 10, 10), bool)
    A[:5, :4, :5] = True  # patient A: 100 voxels, perfect
    B = np.zeros((10, 10, 10), bool)
    B[0, :2, :5] = True  # patient B: 10 voxels, prediction empty
    mean = (metrics.dice_binary(A, A) + metrics.dice_binary(np.zeros_like(B), B)) / 2
    assert mean == pytest.approx(0.5)
    pooled = 2 * (100 + 0) / ((100 + 0) + (100 + 10))
    assert pooled == pytest.approx(200 / 210)  # ≈ 0.952 — hides the failure


def test_empty_rules():
    E = np.zeros((5, 5, 5), bool)
    F = np.ones((5, 5, 5), bool)
    assert metrics.dice_binary(E, E) == 1.0
    assert metrics.dice_binary(E, F) == 0.0 and metrics.dice_binary(F, E) == 0.0


def test_undefined_is_nan_with_reason():
    E = np.zeros((5, 5, 5), bool)
    m = metrics.seg_metrics(E, E, (1, 1, 1))
    assert np.isnan(m["sensitivity"]) and np.isnan(m["precision"]) and np.isnan(m["vs"]) and np.isnan(m["hd95_mm"])
    assert "sens_undef" in m["flags"] and "distance_undef" in m["flags"]


def test_half_overlap():
    P = np.zeros((30, 10, 10), bool)
    P[0:10] = True
    G = np.zeros((30, 10, 10), bool)
    G[5:15] = True
    assert metrics.dice_binary(P, G) == pytest.approx(0.5)


@pytest.mark.parametrize("ax", [0, 1, 2])
def test_shifted_cube_hausdorff_anisotropic(ax):
    sp = (0.7, 1.3, 2.5)
    P = np.zeros((40, 40, 40), bool)
    P[10:22, 10:22, 10:22] = True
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


# ---------------------------------------------------------------- post-processing rules (pre-registered)
def _split_lung():
    """Two lungs, the right one split by a 'tumour' slab into two large parts, plus a small false-positive speck."""
    m = np.zeros((40, 30, 30), np.uint8)
    m[3:15, 5:25, 3:27] = 1  # lung A
    m[22:37, 5:25, 3:13] = 1  # lung B, part 1
    m[22:37, 5:25, 17:27] = 1  # lung B, part 2 (separated by z = 13..16)
    m[1, 1, 1] = 1  # speck (< 1 % of the volume)
    return m


def test_postprocess_rules_on_split_lung():
    from src import evaluation

    m = _split_lung()
    sf = evaluation.postprocess(m, "size_filter", 2, 0.01)
    k2 = evaluation.postprocess(m, "keep_2", 2, 0.01)
    assert sf.sum() == m.sum() - 1  # speck removed, every lung part kept
    assert k2.sum() < sf.sum() - 1000  # keep_2 deletes one large part of the split lung
    assert np.array_equal(evaluation.postprocess(m, "none"), m)
    assert np.array_equal(evaluation.postprocess(m, True, 2, 0.01), k2)  # legacy bool → keep_2
    rep = evaluation.component_report(m, sf, 1.0)
    assert rep == dict(components_before_post=4, components_after_post=3, components_removed=1, removed_volume_mL=1.0)


def _ab(rows):
    import json

    import pandas as pd

    return pd.DataFrame(
        [
            dict(
                threshold=t,
                postprocess=r,
                mean_dice=float(np.mean(d)),
                min_dice=float(np.min(d)),
                per_patient=json.dumps(d),
            )
            for t, r, d in rows
        ]
    )


def test_select_prefers_size_filter_on_near_tie():
    from src import evaluation

    ab = _ab([(0.5, "none", [0.95, 0.96]), (0.5, "keep_2", [0.957, 0.965]), (0.5, "size_filter", [0.956, 0.965])])
    assert evaluation.select_threshold_post(ab, 0.5) == (0.5, "size_filter")


def test_select_keep2_only_when_clearly_better_and_none_when_harmful():
    from src import evaluation

    ab = _ab([(0.5, "none", [0.95, 0.96]), (0.5, "keep_2", [0.96, 0.97]), (0.5, "size_filter", [0.951, 0.961])])
    assert evaluation.select_threshold_post(ab, 0.5) == (0.5, "keep_2")
    ab = _ab([(0.5, "none", [0.95, 0.96]), (0.5, "keep_2", [0.99, 0.90]), (0.5, "size_filter", [0.94, 0.95])])
    assert evaluation.select_threshold_post(ab, 0.5) == (0.5, "none")  # none has the highest mean


def test_select_threshold_moves_only_on_clear_gain():
    from src import evaluation

    rows = [(t, r, [0.95, 0.96]) for t in (0.4, 0.5) for r in ("none", "keep_2", "size_filter")]
    assert evaluation.select_threshold_post(_ab(rows), 0.5)[0] == 0.5
    rows = [(0.4, r, [0.96, 0.97]) for r in ("none", "keep_2", "size_filter")] + [
        (0.5, r, [0.95, 0.96]) for r in ("none", "keep_2", "size_filter")
    ]
    assert evaluation.select_threshold_post(_ab(rows), 0.5)[0] == 0.4  # gain 0.01 > 0.002


@pytest.mark.parametrize("rule", ["none", "keep_2", "keep2", "size_filter"])
def test_postprocess_empty_input_returns_empty(rule):
    from src import evaluation

    m = np.zeros((7, 8, 9), np.uint8)
    out = evaluation.postprocess(m, rule, 2, 0.01)
    assert out.shape == m.shape and out.dtype == np.uint8 and out.sum() == 0


@pytest.mark.parametrize("rule", ["keep_2", "size_filter"])
def test_postprocess_single_component_unchanged(rule):
    from src import evaluation

    m = np.zeros((20, 20, 20), np.uint8)
    m[5:15, 5:15, 5:15] = 1
    assert np.array_equal(evaluation.postprocess(m, rule, 2, 0.01), m)


def test_postprocess_all_specks():
    """200 equal isolated voxels: each is 0.5 % of V < 1 %, so both filtering rules return an empty mask."""
    from src import evaluation

    m = np.zeros((40, 40, 40), np.uint8)
    idx = np.argwhere(np.ones((10, 10, 2), bool))[:200] * 3
    m[tuple(idx.T)] = 1
    assert m.sum() == 200
    for rule in ("keep_2", "size_filter"):
        out = evaluation.postprocess(m, rule, 2, 0.01)
        assert out.dtype == np.uint8 and out.sum() == 0


def test_dice_of_empty_prediction_is_zero():
    m = np.zeros((5, 5, 5), np.uint8)
    g = m.copy()
    g[2, 2, 2] = 1
    assert metrics.dice_binary(m, g) == 0.0
