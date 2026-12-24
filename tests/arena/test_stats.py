import numpy as np
import pytest

from deadrecall.arena import stats

INF = float("inf")


def test_percentile_is_an_order_statistic():
    x = np.arange(1, 21)  # 20 seeds
    assert stats.percentile(x, 95) == 19 and stats.percentile(x, 100) == 20
    assert stats.percentile([7.0], 95) == 7


def test_summaries_survive_failed_runs():
    x = [1.0, 2.0, INF, INF]
    assert stats.median(x) == INF and stats.median([1, 2, 3, INF]) == 2.5
    assert stats.percentile(x, 50) == 2 and stats.percentile(x, 95) == INF
    assert stats.worst([1.0, INF, 2.0], [1000, 1001, 1002]) == (INF, 1001)
    assert stats.median_interval([1.0, 2.0, 3.0, INF])[1] == INF


def test_nan_is_refused_rather_than_ignored():
    for f in (stats.median, lambda v: stats.percentile(v, 95), stats.median_interval):
        with pytest.raises(ValueError):
            f([1.0, np.nan])


def test_paired_bootstrap_uses_the_pairing():
    hard = np.random.default_rng(1).uniform(0, 100, 21)  # seeds differ a lot, methods by 1 m
    assert stats.paired_bootstrap(hard + 1, hard) == pytest.approx((1, 1, 1))


def test_paired_difference_is_the_median_of_the_differences():
    a, b = [1.0, 5.0, 9.0], [2.0, 9.0, 3.0]  # differences -1, -4, 6; medians 5 and 3
    value, low, high = stats.paired_difference(a, b)
    assert (value, low, high) == (-1, -INF, INF)  # three seeds bound nothing at 95%
    assert stats.paired_bootstrap(a, b)[0] == 2
    assert stats.paired_difference([INF, INF], [1.0, INF]) == (INF, -INF, INF)  # n is too small
    assert stats.paired_difference([INF, 1.0], [1.0, INF])[0] == 0  # each side failed once


def test_reduction():
    assert stats.paired_bootstrap([2.0] * 5, [10.0] * 5, "reduction") == pytest.approx((0.8,) * 3)


def test_comparisons_with_failures_never_give_nan():
    ok, dead = [1.0, 1.0, 1.0], [INF, INF, INF]
    assert stats.paired_bootstrap(dead, ok) == (INF, INF, INF)
    assert stats.paired_bootstrap(dead, dead) == (0, 0, 0)
    assert stats.paired_bootstrap(dead, ok, "reduction") == (-INF, -INF, -INF)
    assert stats.paired_bootstrap(ok, dead, "reduction") == (1, 1, 1)
    assert stats.paired_bootstrap([1.0, INF, 1.0], ok) == (0, 0, INF)


def test_bootstrap_interval_covers_about_95_percent():
    rng = np.random.default_rng(2)
    hits = 0
    for i in range(300):
        low, high = stats.median_interval(rng.normal(0, 1, 20), seed=i, resamples=500)
        hits += low <= 0 <= high
    assert 0.90 <= hits / 300 <= 0.985


def test_rate_interval_of_no_failures_is_not_zero_wide():
    low, high = stats.rate_interval(0, 20)
    assert low == 0 and high == pytest.approx(1 - 0.025 ** (1 / 20))
    assert stats.rate_interval(20, 20)[1] == 1
    with pytest.raises(ValueError):
        stats.rate_interval(0, 0)


def test_length_mismatch():
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1.0], [1.0, 2.0])


def test_exact_median_interval():
    x = np.random.default_rng(0).permutation(np.arange(1.0, 21.0))
    assert stats.exact_median_interval(x) == (6.0, 15.0)
    assert stats.exact_median_interval([1.0] * 5) == (-INF, INF)
    draws = np.random.default_rng(1).exponential(size=(4000, 20))
    low, high = np.array([stats.exact_median_interval(d) for d in draws]).T
    assert np.mean((low <= np.log(2)) & (np.log(2) <= high)) > 0.95
