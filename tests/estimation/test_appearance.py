import numpy as np
import pytest
from scipy.stats import truncnorm

from deadrecall.registry import build


def tnorm(mu, sd):
    return truncnorm((-1 - mu) / sd, (1 - mu) / sd, loc=mu, scale=sd)


SAME, BULK, ALIASED = tnorm(0.9, 0.05), tnorm(0.0, 0.13), 0.1


def draw_different(n, rng):
    """Different places, a tenth of which look exactly like the query's place."""
    aliased = rng.random(n) < ALIASED
    return np.where(aliased, SAME.rvs(n, random_state=rng), BULK.rvs(n, random_state=rng))


def true_ratio(s):
    return SAME.pdf(s) / (ALIASED * SAME.pdf(s) + (1 - ALIASED) * BULK.pdf(s))


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(1)
    return build("appearance", "kde_ratio").fit(
        SAME.rvs(3000, random_state=rng), draw_different(20000, rng)
    )


def test_monotone_and_finite_everywhere(model):
    lr = model.log_ratio(np.linspace(-1, 1, 5001))
    assert np.isfinite(lr).all() and (np.diff(lr) >= 0).all()
    assert lr[0] < -3 and lr[-1] > 1
    assert model.log_ratio(np.array([-1.0001, 1.0001])).tolist() == [lr[0], lr[-1]]


def test_ratio_is_bounded_by_the_sample_size():
    rng = np.random.default_rng(2)
    m = build("appearance", "kde_ratio").fit(
        SAME.rvs(200, random_state=rng), BULK.rvs(500, random_state=rng)
    )
    lr = m.log_ratio(np.array([-1.0, 1.0]))
    assert lr[1] <= np.log(501) + 1e-6 and lr[0] >= -np.log(201) - 1e-6
    assert lr[1] > np.log(400)  # and the bound is nearly reached for separable classes


def test_matches_the_analytic_ratio_under_aliasing(model):
    s = SAME.rvs(4000, random_state=np.random.default_rng(3))
    error = model.log_ratio(s) - np.log(true_ratio(s))
    assert abs(np.median(error)) < 0.1
    assert np.percentile(np.abs(error), 95) < 0.35


def test_mean_ratio_over_fresh_different_pairs_is_one(model):
    ratio = np.exp(model.log_ratio(draw_different(50000, np.random.default_rng(4))))
    assert ratio.mean() == pytest.approx(1.0, abs=0.06)


@pytest.mark.parametrize("prior", [0.5, 0.1])
def test_posterior_is_calibrated_on_fresh_data(model, prior):
    rng = np.random.default_rng(5)
    n = 60000
    is_same = rng.random(n) < prior
    s = np.where(is_same, SAME.rvs(n, random_state=rng), draw_different(n, rng))
    odds = np.exp(model.log_ratio(s)) * prior / (1 - prior)
    p = odds / (1 + odds)
    checked = 0
    for lo in np.arange(0, 1, 0.1):
        inside = (p >= lo) & (p < lo + 0.1)
        if inside.sum() >= 300:
            checked += 1
            assert is_same[inside].mean() == pytest.approx(p[inside].mean(), abs=0.05)
    assert checked >= 2


def test_degenerate_and_bad_input():
    m = build("appearance", "kde_ratio")
    with pytest.raises(RuntimeError):
        m.log_ratio(np.zeros(1))
    with pytest.raises(ValueError):
        m.fit(np.ones(3), np.zeros(100))
    with pytest.raises(ValueError):
        m.fit(np.full(20, np.nan), np.zeros(100))
    m.fit(np.ones(50), np.zeros(50))  # noiseless descriptors
    lr = m.log_ratio(np.array([0.0, 1.0]))
    assert np.isfinite(lr).all() and lr[0] < 0 < lr[1]
    with pytest.raises(ValueError):
        m.log_ratio(np.array([np.nan]))
