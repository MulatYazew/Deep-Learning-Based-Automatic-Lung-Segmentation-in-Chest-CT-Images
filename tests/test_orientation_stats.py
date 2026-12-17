"""Majority-vote reliability used by the orientation check (regression tests for the corrected statistics).

The majority of n votes is wrong when X ≥ ⌊n/2⌋ + 1 (n = 10 → 6); ties are counted separately; the uncertainty of the
error rate enters through a one-sided Clopper–Pearson bound."""

import pandas as pd
import pytest
from scipy import stats

from src import data_analysis as da


def test_n10_threshold_is_6_not_votes():
    m = da.majority_error_prob(10, 0.0833)
    assert m["threshold"] == 6
    assert m["p_wrong"] == pytest.approx(stats.binom.sf(5, 10, 0.0833), rel=1e-12)
    assert m["p_wrong"] > da.binom_tail(10, 9, 0.0833) * 1000  # the old P(X ≥ 9) understated it ~10⁴×
    assert m["p_tie"] == pytest.approx(stats.binom.pmf(5, 10, 0.0833), rel=1e-12)


@pytest.mark.parametrize("n,thr", [(1, 1), (2, 2), (3, 2), (4, 3), (9, 5), (10, 6), (11, 6)])
def test_threshold_even_and_odd(n, thr):
    assert da.majority_error_prob(n, 0.2)["threshold"] == thr
    if n % 2:
        assert da.majority_error_prob(n, 0.2)["p_tie"] == 0.0


@pytest.mark.parametrize("p", [0.0, 0.01, 0.1, 0.3, 0.5, 1.0])
def test_against_scipy_and_bounds(p):
    for n in (1, 2, 5, 10, 25):
        m = da.majority_error_prob(n, p)
        assert m["p_wrong"] == pytest.approx(stats.binom.sf(n // 2, n, p), abs=1e-15)
        assert 0.0 <= m["p_wrong_or_tie"] <= 1.0 + 1e-12
    assert da.majority_error_prob(10, 0.5)["p_wrong"] == pytest.approx((1 - stats.binom.pmf(5, 10, 0.5)) / 2)


def test_tie_small_sample():
    m = da.majority_error_prob(2, 0.1)
    assert m["p_tie"] == pytest.approx(2 * 0.1 * 0.9) and m["p_wrong"] == pytest.approx(0.01)


@pytest.mark.parametrize("args", [(0, 0.1), (10, -0.1), (10, 1.5), (2.5, 0.1)])
def test_invalid_inputs(args):
    with pytest.raises(ValueError):
        da.majority_error_prob(*args)


def test_binom_tail_edges_and_posterior():
    assert da.binom_tail(10, 0, 0.3) == 1.0 and da.binom_tail(10, 11, 0.3) == 0.0
    assert da.posterior_majority_wrong(10, 5, 0.2) == pytest.approx(0.5)  # tie → no information
    assert da.posterior_majority_wrong(10, 9, 0.1) < da.posterior_majority_wrong(10, 7, 0.1)
    with pytest.raises(ValueError):
        da.posterior_majority_wrong(10, 11, 0.1)


def test_clopper_pearson_upper_bound():
    assert da.error_rate_upper_bound(5, 60) == pytest.approx(stats.beta.ppf(0.95, 6, 55))
    assert da.error_rate_upper_bound(0, 60) == pytest.approx(1 - 0.05 ** (1 / 60))  # exact for 0 errors
    assert da.error_rate_upper_bound(60, 60) == 1.0 and da.error_rate_upper_bound(5, 60) > 5 / 60
    with pytest.raises(ValueError):
        da.error_rate_upper_bound(61, 60)


def test_hidden_consensus_regression_on_g3_numbers():
    hid = pd.DataFrame(dict(patient=[f"LUNG1-{i:03d}" for i in range(1, 11)], codes=["LAS"] * 8 + ["RAS", "LAS"]))
    acc = {da.RULES[0]: (55, 60), da.RULES[1]: (59, 60), da.RULES[2]: (56, 60)}
    codes, out = da.hidden_consensus(hid, acc)
    assert codes == ("L", "A", "S")
    lr = out["axis0=L"]
    assert lr["votes"] == "9/10" and lr["dissent"] == ["LUNG1-009"]
    assert lr["p_majority_wrong_hat"] == pytest.approx(5.23e-5, rel=1e-2)
    assert lr["p_majority_wrong_ucb"] == pytest.approx(2.49e-3, rel=1e-2)  # > 1e-3: the gate must not pass
    assert lr["p_majority_wrong"] == lr["p_majority_wrong_ucb"]


def test_hidden_consensus_tie_raises():
    hid = pd.DataFrame(dict(patient=list("abcd"), codes=["LAS", "LAS", "RAS", "RAS"]))
    acc = {da.RULES[0]: (55, 60), da.RULES[1]: (59, 60), da.RULES[2]: (56, 60)}
    with pytest.raises(ValueError, match="tie"):
        da.hidden_consensus(hid, acc)
