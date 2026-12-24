"""PROJECT.md 3.4, trap 1: what happens when memory was written by the filter that reads it.

Consistency is judged across seeds at the end of a lap, never by pooling time steps, which are not
independent. A consistent filter has a mean normalised NEES of 1 and covers the truth in 95% of
seeds. Seeds and thresholds were fixed after one look at seeds 100-199 with six laps; the filter's
parameters are the defaults and were not adjusted to pass.
"""

from drift_toy import study

SEEDS = range(300, 340)


def test_control_dead_reckoning_is_consistent():
    r = study(SEEDS, None)
    assert 0.7 < r["nees"][-1] < 1.4 and r["cover"][-1] > 0.85


def test_control_independent_memory_is_consistent_without_a_fix():
    r = study(SEEDS, "none", memory="true")
    assert 0.7 < r["nees"][-1] < 1.4 and r["cover"][-1] > 0.85
    assert r["rmse"][-1] < 0.6


def test_none_becomes_overconfident_on_online_memory():
    r = study(SEEDS, "none")
    assert r["nees"][-1] > 5 and r["cover"][-1] < 0.5


def test_covariance_intersection_stays_consistent_and_still_helps():
    r = study(SEEDS, "ci")
    assert (r["nees"] < 1.4).all() and (r["cover"] > 0.9).all()
    # A filter that never updates is trivially consistent, so check that this one works.
    assert r["accepted"] > 0.3
    assert r["rmse"][-1] < 0.8 * study(SEEDS, None)["rmse"][-1]


def test_fixed_inflation_is_better_than_none_but_not_consistent():
    """A known failure, recorded so that nobody trusts ``"inflate"`` by mistake."""
    r = study(SEEDS, "inflate")
    assert r["nees"][-1] < 0.5 * study(SEEDS, "none")["nees"][-1]
    assert r["nees"][-1] > 1.8 and r["cover"][-1] < 0.8
