import numpy as np
import pytest
from drift_toy import aliased_run, fit_appearance
from estimation_toys import make_candidates, make_context, random_spd
from scipy.stats import chi2

from deadrecall.contracts import Belief, Fusion, wrap_angle
from deadrecall.estimation.ekf import ci_omega
from deadrecall.estimation.gaussian_sum import ci_omegas
from deadrecall.registry import build

FULL = {"name": "F2", "look_length": 0.0}  # every look counts in full


def f2(**kw):
    return build("fusion", {"name": "F2", **kw})


def prior_at(x=0.0, y=0.0, theta=0.0, var=(4.0, 4.0, 0.01)):
    return Belief.single([x, y, theta], np.diag(var))


def look(at, weight=0.5, var=4.0):
    """One match and a null, with a null density that makes the arithmetic easy to follow."""
    return Belief(np.array([at], float), np.eye(2)[None] * var, np.array([weight]), 1 - weight)


def test_batched_intersection_weight_matches_the_scalar_one():
    rng = np.random.default_rng(20)
    p = np.array([random_spd(rng, 3, -2, 2) for _ in range(200)])
    for d in (2, 3):
        r = np.array([random_spd(rng, d, -2, 2) for _ in range(200)])
        expected = [ci_omega(a, b) for a, b in zip(p, r, strict=True)]
        np.testing.assert_allclose(ci_omegas(p, r), expected, atol=1e-6)


@pytest.mark.parametrize("mode", ["ci", "inflate", "none"])
@pytest.mark.parametrize("dim", [2, 3])
def test_a_certain_match_is_the_f1_update(mode, dim):
    z = Belief.single([3.0, 1.0, 0.1][:dim], np.diag([1.0, 1.0, 0.01][:dim]))
    prior = prior_at(var=(9.0, 6.0, 0.02))
    a = f2(correlation=mode).update(prior, z, make_context(moved=0.5))
    b = build("fusion", {"name": "F1", "correlation": mode}).update(prior, z, make_context())
    np.testing.assert_allclose(a.posterior.means, b.posterior.means, atol=1e-7)
    np.testing.assert_allclose(a.posterior.covs, b.posterior.covs, atol=1e-7)
    assert a.accepted and a.null_weight == 0 and a.info["moved"]


def test_a_doubtful_match_opens_a_branch_and_null_keeps_the_pose():
    prior = prior_at()
    c = make_candidates([[4, 0]])
    f = f2(look_length=0.0, area=100.0, correlation="none")
    assert isinstance(f, Fusion)
    out = f.update(prior, look([4, 0], 0.2), make_context(c))
    density = np.exp(-0.5 * 16 / 8) / (2 * np.pi * 8)
    odds = 0.2 * density / (0.8 / 100)
    weights = np.array([1, odds]) / (1 + odds)
    np.testing.assert_allclose(out.posterior.weights, weights)
    np.testing.assert_array_equal(out.posterior.means[0], prior.means[0])
    np.testing.assert_array_equal(out.posterior.covs[0], prior.covs[0])
    np.testing.assert_allclose(out.posterior.means[1], [2, 0, 0], atol=1e-12)
    np.testing.assert_allclose(out.responsibilities, weights[1:])
    assert out.null_weight == pytest.approx(weights[0])
    assert out.info["branches"] == 2 and out.info["heaviest"] == pytest.approx(weights[0])
    assert out.accepted and not out.info["moved"]


def two_branches(gap=40.0, var=(0.1, 0.1, 0.01)):
    return Belief(np.array([[0.0, 0, 0], [gap, 0, 0]]), np.tile(np.diag(var), (2, 1, 1)),
                  np.array([0.5, 0.5]))


def test_when_ci_declines_the_pose_stays_and_the_evidence_counts():
    """P = 0.1 against R = 4: covariance intersection does not move the branch."""
    prior = two_branches()
    f = f2(look_length=0.0, area=1000.0)
    out = f.update(prior, look([40.0, 0.0]), make_context(make_candidates([[40, 0]])))
    odds = 1000 / (2 * np.pi * 4.1)
    assert len(out.posterior.weights) == 2  # no twin of the matched branch
    np.testing.assert_allclose(out.posterior.weights, [(1 + odds) / (2 + odds), 1 / (2 + odds)])
    np.testing.assert_array_equal(out.posterior.means[0], prior.means[1])
    np.testing.assert_array_equal(out.posterior.covs[0], prior.covs[1])
    assert out.accepted
    # Alone, the same branch has nobody to gain on: nothing changes and the prior comes back.
    one = prior_at(var=(0.1, 0.1, 0.01))
    out = f.update(one, look([0.0, 0.0]), make_context())
    assert out.posterior is one and not out.accepted and out.null_weight < 0.5


@pytest.mark.parametrize("n", [1, 4, 12, 60])
def test_a_look_seen_many_times_in_passing_counts_once(n):
    """Trap 1. n looks at one place over 3 m carry the evidence of one, whatever n is."""
    f = f2(area=1000.0)
    belief, z = two_branches(), look([40.0, 0.0])
    for _ in range(n):
        belief = f.update(belief, z, make_context(moved=3.0 / n)).posterior
    odds = 1 + 1000 / (2 * np.pi * 4.1)
    assert belief.weights[0] / belief.weights[1] == pytest.approx(odds, rel=1e-6)

    naive, g = two_branches(), f2(area=1000.0, look_length=0.0, prune=0.0)
    for _ in range(min(n, 4)):
        naive = g.update(naive, z, make_context(moved=3.0 / n)).posterior
    assert naive.weights[0] / naive.weights[1] == pytest.approx(odds ** min(n, 4), rel=1e-6)


def test_repeats_do_not_drain_null_into_a_new_branch_either():
    """Branching is evidence too: null must not be asked the same question at every step."""
    z, n = look([4.0, 0.0], 0.2, var=30.0), 12  # intersection declines, so only weights move
    beside = two_branches(gap=200.0, var=(4, 4, 0.01))
    one = f2(area=1000.0).update(beside, z, make_context(moved=3.0)).posterior
    many = beside
    for _ in range(n):
        many = f2(area=1000.0).update(many, z, make_context(moved=3.0 / n)).posterior
    np.testing.assert_allclose(many.weights, one.weights, rtol=1e-6)


def test_a_robot_that_stands_still_learns_nothing_new():
    prior = two_branches()
    out = f2(area=1000.0).update(prior, look([40.0, 0.0]), make_context(moved=0.0))
    assert out.posterior is prior and not out.accepted


def test_doubtful_matches_never_pull_the_null_branch():
    """The soft pull that lost F1: one weak look-alike after another, always to the same side."""
    prior = prior_at(var=(25.0, 25.0, 0.01))
    belief, f = prior, f2(area=1000.0)
    pulled = build("fusion", {"name": "F1", "area": 1000.0, "max_null": 1.0})
    soft = prior
    for _ in range(60):
        z = look([6.0, 0.0], 0.02)
        belief = f.update(belief, z, make_context(moved=0.5)).posterior
        soft = pulled.update(soft, z, make_context()).posterior
    null = np.argmin(np.abs(belief.means[:, 0]))
    np.testing.assert_allclose(belief.means[null], prior.means[0], atol=1e-12)
    assert belief.covs[null, 2, 2] == pytest.approx(0.01, rel=0.02)
    assert soft.means[0, 0] > 1.0  # what F1 did


def test_merging_keeps_the_heavier_pose_and_the_total_weight():
    cov = np.tile(np.diag([1.0, 1.0, 0.01]), (3, 1, 1))
    f = f2()
    near = np.array([[0.0, 0, np.pi - 0.01], [0.3, 0, -np.pi + 0.01], [8.0, 0, 0]])
    m, p, w, lost, _ = f._reduce(near, cov, np.array([0.5, 0.3, 0.2]))
    np.testing.assert_allclose(w, [0.8, 0.2])
    np.testing.assert_array_equal(m[0], near[0])
    assert p[0, 0, 0] == pytest.approx(1 + 0.3 / 0.8 * 0.3**2)
    assert p[0, 2, 2] == pytest.approx(0.01 + 0.3 / 0.8 * 0.02**2)
    assert lost == pytest.approx(0)
    # Beyond half a standard deviation the two stay apart, however light one of them is.
    apart = np.array([[0.0, 0, 0], [0.6, 0, 0], [8.0, 0, 0]])
    assert len(f._reduce(apart, cov, np.array([0.9, 0.001, 0.099]))[2]) == 3


def test_pruning_and_the_cap_report_what_they_discard():
    means = np.column_stack([np.arange(5) * 50.0, np.zeros(5), np.zeros(5)])
    covs = np.tile(np.eye(3), (5, 1, 1))
    weights = np.array([1, 4, 2, 0, 3]) / 10
    m, _, w, lost, capped = f2(max_branches=2, prune=0.15)._reduce(means, covs, weights)
    np.testing.assert_allclose(m[:, 0], [50, 200])
    np.testing.assert_allclose(w, [4 / 7, 3 / 7])
    assert lost == pytest.approx(0.3)  # 0.1 by prune, 0.2 by the cap
    assert capped == pytest.approx(0.2)


@pytest.mark.parametrize("dim", [2, 3])
def test_empty_measurement_leaves_every_branch_alone(dim):
    prior = two_branches()
    f = f2()
    f.reset()
    out = f.update(prior, Belief.nothing(dim), make_context(moved=0.5))
    assert out.posterior is prior and not out.accepted and out.null_weight == 1.0
    assert out.info["branches"] == 2 and out.submap_corrections == {}


@pytest.mark.parametrize("mode", ["ci", "inflate", "none"])
def test_random_stress(mode):
    rng = np.random.default_rng(21)
    f = f2(correlation=mode, gate=1.0, max_branches=8, area=1000.0)
    for i in range(300):
        d, h, b = 2 + i % 2, int(rng.integers(1, 6)), int(rng.integers(1, 6))
        prior = Belief(rng.uniform(-3, 3, (b, 3)), np.array([random_spd(rng, 3) for _ in range(b)]),
                       rng.dirichlet(np.ones(b)))
        w = rng.dirichlet(np.ones(h + 1))
        z = Belief(rng.uniform(-3, 3, (h, d)), np.array([random_spd(rng, d) for _ in range(h)]),
                   w[:h], float(w[h]))
        c = make_candidates(np.zeros((h, 2)))
        out = f.update(prior, z, make_context(c, moved=rng.uniform(0, 4)))  # Belief checks itself
        post = out.posterior
        assert len(post.weights) <= 8 and np.linalg.eigvalsh(post.covs).min() > 0
        assert out.responsibilities.sum() + out.null_weight == pytest.approx(1)
        assert (np.abs(wrap_angle(post.means[:, 2]) - post.means[:, 2]) < 1e-12).all()


def test_bad_parameters_are_rejected():
    for bad in ({"area": 0}, {"look_length": -1}, {"prune": 1.0}, {"max_branches": 0}):
        with pytest.raises(ValueError):
            f2(**bad)


def test_counting_every_look_makes_the_filter_overconfident():
    """Trap 1 on the whole chain: each place is seen four times in passing, ten places per look."""
    model = fit_appearance(10)

    def outside(fusion):
        steps = []
        for seed in range(700, 703):
            aliased_run(seed, model, "D3", fusion, 10, looks_per_place=4, trace=steps)
        return np.mean(np.array(steps)[:, 2] > chi2.ppf(0.95, 2))

    assert outside("F2") < 0.05 < 0.10 < outside(FULL)
