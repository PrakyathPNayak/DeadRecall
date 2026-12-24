"""D3, F1 and covariance intersection against numerics that share no code with src/.

Slower and wider versions, with tables, are in reports/review/scripts/.
"""

import numpy as np
import pytest

from deadrecall.contracts import Belief, Candidates, StepContext
from deadrecall.estimation.ekf import ci_omega
from deadrecall.registry import build

SIGMA = 1.5
GRID = np.linspace(-60, 60, 961)
X, Y = np.meshgrid(GRID, GRID)
CELL = (GRID[1] - GRID[0]) ** 2


class GivenRatio:
    """An appearance model that returns the ratio stored in the similarity column."""

    def fit(self, same, different):
        return self

    def log_ratio(self, similarity):
        return 10 * np.asarray(similarity)


def candidates(xy, ratio):
    k, s = len(xy), np.log(np.asarray(ratio, float)) / 10
    return Candidates(np.arange(k), s, s, np.c_[xy, np.zeros(k)], np.zeros((k, 3, 3)),
                      np.zeros(k, int), np.zeros(k), k)


def bump(x, y, var):
    return np.exp(-((X - x) ** 2 + (Y - y) ** 2) / (2 * var))


def chain(xy, ratio, std, **decoder):
    c = candidates(xy, ratio)
    prior = Belief.single(np.zeros(3), np.diag([std**2, std**2, 0.01]))
    d3 = build("decoder", {"name": "D3", **decoder}, appearance_model=GivenRatio())
    f1 = build("fusion", {"name": "F1", "correlation": "none", "gate": 1.0})
    context = StepContext(0.0, c, 0, {}, np.zeros(3), np.eye(3))
    return f1.update(prior, d3.decode(c, prior), context)


def exact(xy, ratio, std, null_prior=0.1):
    p = bump(0, 0, std**2) / (2 * np.pi * std**2) * CELL
    here = np.array([(p * bump(a, b, SIGMA**2)).sum() for a, b in xy])
    w = (1 - null_prior) * here * ratio
    null = 1 - (1 - null_prior) * here.sum()
    return w / (w.sum() + null)


PLACES, RATIO = np.array([[2.0, 1.0], [-9.0, 4.0], [15.0, 0.0]]), np.array([35.0, 35.0, 8.0])


@pytest.mark.parametrize("std", [5.0, 10.0])
def test_occupancy_posterior_is_right_for_an_uncertain_robot(std):
    np.testing.assert_allclose(
        chain(PLACES, RATIO, std).responsibilities, exact(PLACES, RATIO, std), rtol=0.1
    )


def test_odds_between_places_are_right_at_any_uncertainty():
    for std in (0.5, 2.0, 10.0):
        r, e = chain(PLACES, RATIO, std).responsibilities, exact(PLACES, RATIO, std)
        np.testing.assert_allclose(r[1:] / r[0], e[1:] / e[0], rtol=1e-3, atol=1e-12)


def test_e1_occupancy_error_only_favours_null_and_fades_with_uncertainty():
    """E1, an accepted limit: null is not reduced by the prior mass on known places."""
    here = np.zeros((1, 2))
    for ratio in (1.0, 8.0, 35.0):
        gaps = [float(exact(here, [ratio], std)[0] - chain(here, [ratio], std).responsibilities[0])
                for std in (0.3, 1.5, 5.0, 10.0)]
        assert min(gaps) > -1e-3 and max(gaps) < 0.42 and gaps[2] < 0.02 and gaps[3] < 0.01


@pytest.mark.xfail(strict=True, reason="E4: a look-alike lost to the top-k cut gets a ratio of 1")
def test_occupancy_does_not_overclaim_when_a_look_alike_is_cut():
    """Two equal look-alikes beside the robot, as at alias x40; the top-k cut keeps only one."""
    near, ratio = np.array([[2.0, 0.0], [-2.0, 0.0]]), np.array([8.0, 8.0])
    claim = chain(near[:1], ratio[:1], 1.0).responsibilities[0]
    assert claim < exact(near, ratio, 1.0)[0] + 0.1


def test_entry_prior_is_conserved_when_entries_merge():
    xy = np.random.default_rng(0).normal(0, 0.2, (10, 2))
    d3 = build("decoder", {"name": "D3", "place_prior": "entry"}, appearance_model=GivenRatio())
    b = d3.decode(candidates(xy, np.ones(10)), Belief.single(np.zeros(3), np.eye(3)))
    assert b.weights.sum() == pytest.approx(0.9)


def spd(rng, n):
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    return (q * 10 ** rng.uniform(-1, 1, n)) @ q.T


def test_ci_weight_is_optimal_and_bounds_any_correlation():
    rng = np.random.default_rng(4000)
    grid = np.linspace(1e-6, 1, 400)
    for _ in range(100):
        p, r = spd(rng, 3), spd(rng, 2)
        w = ci_omega(p, r)

        def information(w, p=p, r=r):
            j = w * np.linalg.inv(p)
            j[:2, :2] += (1 - w) * np.linalg.inv(r)
            return j

        best = max(np.linalg.slogdet(information(g))[1] for g in grid)
        assert np.linalg.slogdet(information(w))[1] >= best - 1e-9
        assert (w == 1.0) == (np.trace(p[:2, :2] @ np.linalg.inv(r)) <= 3)
        # The strongest cross-covariance that these marginals allow.
        u, _, vt = np.linalg.svd(rng.normal(size=(3, 2)), full_matrices=False)
        cross = np.linalg.cholesky(p) @ u @ vt @ np.linalg.cholesky(r).T
        claimed = np.linalg.inv(information(w))
        gain = claimed[:, :2] @ np.linalg.inv(r) * (1 - w)
        a = np.eye(3)
        a[:, :2] -= gain
        actual = a @ p @ a.T + gain @ r @ gain.T + a @ cross @ gain.T + gain @ cross.T @ a.T
        assert np.linalg.eigvalsh(claimed - actual).min() > -1e-9 * np.trace(claimed)


def test_f1_matches_the_exact_mixture_posterior():
    """Position moments of prior x (mixture + null), integrated on the grid."""
    rng = np.random.default_rng(4001)
    for _ in range(5):
        p, z, r = spd(rng, 3), rng.normal(0, 4, (3, 2)), np.array([spd(rng, 2) for _ in range(3)])
        w, area = rng.dirichlet(np.ones(4)), 200.0
        at = np.stack([X, Y], axis=-1)

        def density(mean, cov, at=at):
            e = at - mean
            q = np.einsum("...i,ij,...j", e, np.linalg.inv(cov), e)
            return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))

        parts = [w[j] * density(z[j], r[j]) for j in range(3)] + [w[3] / area]
        joint = np.stack([density(np.zeros(2), p[:2, :2]) * x for x in parts]) * CELL
        total = joint.sum()
        f1 = build("fusion", {"name": "F1", "correlation": "none", "gate": 1.0, "area": area,
                                  "max_null": 1.0})
        c = candidates(np.zeros((0, 2)), np.zeros(0) + 1)
        context = StepContext(0.0, c, 0, {}, np.zeros(3), np.eye(3))
        out = f1.update(Belief.single(np.zeros(3), p), Belief(z, r, w[:3], w[3]), context)
        mean = np.einsum("jab,abi->i", joint, at) / total
        cov = np.einsum("jab,abi,abk->ik", joint, at - mean, at - mean) / total
        assert out.null_weight == pytest.approx(joint[3].sum() / total, abs=1e-3)
        np.testing.assert_allclose(out.posterior.means[0, :2], mean, atol=2e-2)
        np.testing.assert_allclose(out.posterior.covs[0, :2, :2], cov, atol=2e-2 * np.trace(cov))
