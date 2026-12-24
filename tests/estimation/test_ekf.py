import numpy as np
import pytest
from estimation_toys import LogLinear, make_candidates, make_context, random_spd

from deadrecall.contracts import Belief, Fusion, wrap_angle
from deadrecall.estimation.ekf import ci_omega
from deadrecall.registry import build

RULES = ["F0", "F1"]
MODES = ["ci", "inflate", "none"]


def fusion(name, **kw):
    return build("fusion", {"name": name, **kw})


def prior_at(x=0.0, y=0.0, theta=0.0, var=(4.0, 4.0, 0.01)):
    return Belief.single([x, y, theta], np.diag(var))


@pytest.mark.parametrize("rule", RULES)
def test_one_candidate_by_hand(rule):
    f = fusion(rule, correlation="none")
    assert isinstance(f, Fusion)
    # P = 4, R = 4: gain 1/2, variance 2, NIS = 4 / 8 on x. Heading is uncorrelated.
    z = Belief.single([2.0, 0.0], np.eye(2) * 4)
    out = f.update(prior_at(), z, make_context(make_candidates([[2, 0]])))
    np.testing.assert_allclose(out.posterior.means[0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(out.posterior.covs[0], np.diag([2, 2, 0.01]), atol=1e-12)
    assert out.accepted and out.null_weight == 0 and out.info["nis"] == pytest.approx(0.5)
    np.testing.assert_allclose(out.responsibilities, [1.0])

    # Inflation 4 makes R = 16: gain 1/5, variance 4 * 16 / 20.
    out = fusion(rule, correlation="inflate", inflation=4).update(prior_at(), z, make_context())
    np.testing.assert_allclose(out.posterior.means[0], [0.4, 0, 0], atol=1e-12)
    np.testing.assert_allclose(np.diag(out.posterior.covs[0]), [3.2, 3.2, 0.01], atol=1e-12)


@pytest.mark.parametrize("rule", RULES)
def test_position_fix_corrects_a_correlated_heading(rule):
    p = np.array([[4.0, 0, 0], [0, 4.0, 0.2], [0, 0.2, 0.05]])
    z = Belief.single([0.0, 2.0], np.eye(2) * 4)
    out = fusion(rule, correlation="none").update(
        Belief.single(np.zeros(3), p), z, make_context()
    )
    np.testing.assert_allclose(out.posterior.means[0], [0, 1, 0.2 / 8 * 2], atol=1e-12)
    assert out.posterior.covs[0, 2, 2] == pytest.approx(0.05 - 0.2**2 / 8)


def test_ci_weight_by_hand():
    # Two states, both measured: one twice as good each way, so by symmetry w = 1/2.
    assert ci_omega(np.diag([4.0, 1.0]), np.diag([1.0, 4.0])) == pytest.approx(0.5, abs=1e-6)
    # Position fix on a pose, P = a R: d/dw [log w + 2 log(w + (1 - w) a)] = 0 -> w = a/(3(a - 1)).
    for a in (2.0, 5.0, 50.0):
        assert ci_omega(np.diag([a, a, 0.01]), np.eye(2)) == pytest.approx(a / (3 * (a - 1)))
    # No gain to be had until a > 1.5.
    assert ci_omega(np.diag([1.5, 1.5, 0.01]), np.eye(2)) == 1.0


@pytest.mark.parametrize("rule", RULES)
def test_ci_matches_the_information_form_and_can_decline(rule):
    p, r = np.diag([50.0, 30.0, 0.04]), np.diag([2.0, 3.0])
    z = Belief.single([3.0, 1.0], r)
    out = fusion(rule).update(Belief.single(np.zeros(3), p), z, make_context())
    w = ci_omega(p, r)
    info = w * np.linalg.inv(p)
    info[:2, :2] += (1 - w) * np.linalg.inv(r)
    np.testing.assert_allclose(out.posterior.covs[0], np.linalg.inv(info), rtol=1e-9)
    expected = np.linalg.solve(info, np.append((1 - w) * np.linalg.solve(r, [3.0, 1.0]), 0))
    np.testing.assert_allclose(out.posterior.means[0], expected, atol=1e-9)

    sure = prior_at(var=(0.1, 0.1, 0.01))
    out = fusion(rule).update(sure, Belief.single([0.1, 0], r), make_context())
    assert out.posterior is sure and not out.accepted and out.null_weight == 0


def test_ci_bounds_the_error_for_any_correlation():
    """The defining property: the reported covariance covers the true one for every coupling."""
    rng = np.random.default_rng(10)
    for _ in range(200):
        p, r = random_spd(rng, 3, -1, 2), random_spd(rng, 2, -1, 1)
        u, _, v = np.linalg.svd(rng.normal(size=(3, 2)), full_matrices=False)
        c = rng.uniform(0, 1) * np.linalg.cholesky(p) @ (u @ v) @ np.linalg.cholesky(r).T
        w = ci_omega(p, r)
        if w == 1.0:
            continue
        s = p[:2, :2] / w + r / (1 - w)
        k = np.linalg.solve(s, p[:2, :] / w).T
        a = np.eye(3)
        a[:, :2] -= k
        claimed = a @ (p / w) @ a.T + k @ (r / (1 - w)) @ k.T
        actual = a @ p @ a.T + k @ r @ k.T + a @ c @ k.T + k @ c.T @ a.T
        assert np.linalg.eigvalsh(claimed - actual).min() > -1e-7 * np.trace(claimed)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("dim", [2, 3])
def test_empty_measurement_leaves_the_prior_alone(rule, mode, dim):
    prior = prior_at(1, 2, 3)
    out = fusion(rule, correlation=mode).update(prior, Belief.nothing(dim), make_context())
    np.testing.assert_array_equal(out.posterior.means, prior.means)
    np.testing.assert_array_equal(out.posterior.covs, prior.covs)
    assert not out.accepted and out.null_weight == 1.0 and out.submap_corrections == {}


@pytest.mark.parametrize("rule", RULES)
def test_gate(rule):
    far = Belief.single([100.0, 0.0], np.eye(2))
    out = fusion(rule, correlation="none").update(prior_at(), far, make_context())
    assert not out.accepted and out.null_weight == 1.0
    out = fusion(rule, correlation="none", gate=1.0).update(prior_at(), far, make_context())
    assert out.accepted and out.posterior.means[0, 0] == pytest.approx(80.0)


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("side", [1, -1])
def test_heading_measurements_wrap_near_pi(rule, side):
    prior = prior_at(theta=side * (np.pi - 0.05), var=(1, 1, 0.01))
    z = Belief.single([0, 0, -side * (np.pi - 0.05)], np.diag([1, 1, 0.01]))
    out = fusion(rule, correlation="none").update(prior, z, make_context())
    assert out.info["nis"] == pytest.approx(0.1**2 / 0.02)
    assert abs(wrap_angle(out.posterior.means[0, 2] - np.pi)) < 1e-9
    assert -np.pi <= out.posterior.means[0, 2] < np.pi


def test_f1_moment_matching_averages_headings_across_pi():
    prior = prior_at(theta=np.pi - 0.01, var=(1, 1, 0.04))
    z = Belief(
        np.array([[0, 0, np.pi - 0.11], [0, 0, -np.pi + 0.09]]),
        np.tile(np.diag([1, 1, 0.04]), (2, 1, 1)),
        np.array([0.5, 0.5]),
    )
    out = fusion("F1", correlation="none").update(prior, z, make_context())
    assert wrap_angle(out.posterior.means[0, 2] - (np.pi - 0.01)) == pytest.approx(0, abs=1e-9)
    # Half the spread of +-0.1 survives the gain of 1/2; the variance is 0.02 + 0.05^2.
    assert out.posterior.covs[0, 2, 2] == pytest.approx(0.02 + 0.05**2)


def test_f1_responsibilities_and_spread_by_hand():
    z = Belief(np.array([[2.0, 0], [-2.0, 0]]), np.tile(np.eye(2) * 4, (2, 1, 1)),
               np.array([0.6, 0.2]), null_weight=0.2)
    c = make_candidates([[2, 0], [-2, 0]])
    out = fusion("F1", correlation="none", area=100.0).update(prior_at(), z, make_context(c))
    density = np.exp(-0.25) / (2 * np.pi * 8)
    b = np.array([0.6 * density, 0.2 * density, 0.2 / 100])
    b /= b.sum()
    np.testing.assert_allclose(out.responsibilities, b[:2])
    assert out.null_weight == pytest.approx(b[2])
    mean = b[0] - b[1]  # component posteriors sit at +1 and -1, the prior at 0
    assert out.posterior.means[0, 0] == pytest.approx(mean)
    var = (b[0] + b[1]) * 2 + b[2] * 4 + (b[0] + b[1]) - mean**2
    assert out.posterior.covs[0, 0, 0] == pytest.approx(var)


def test_f1_null_density_uses_the_heading_range():
    z2 = Belief(np.zeros((1, 2)), np.eye(2)[None], np.array([0.5]), 0.5)
    z3 = Belief(np.zeros((1, 3)), np.diag([1, 1, 0.99])[None], np.array([0.5]), 0.5)
    f = fusion("F1", correlation="none", area=50.0)
    prior = prior_at(var=(1, 1, 0.01))
    odds = [(1 - n) / n for n in (f.update(prior, z, make_context()).null_weight for z in (z2, z3))]
    assert odds[0] == pytest.approx(50 / (2 * np.pi * 2))
    assert odds[1] / odds[0] == pytest.approx(2 * np.pi / np.sqrt(2 * np.pi * 1.0))


def test_two_look_alikes_end_to_end():
    """The prior settles which look-alike is meant; a mean of both would fail the gate."""
    c = make_candidates([[40, 0], [1, 0]], [0.9, 0.9], n_searched=50)
    prior = prior_at(var=(9, 9, 0.01))
    d3 = build("decoder", "D3", appearance_model=LogLinear())
    out = fusion("F1").update(prior, d3.decode(c, prior), make_context(c))
    # Odds against null: ratio e^4 * place area * density of the prior at the place (S = 11.35).
    s = 9 + 0.1 + 1.5**2
    odds = np.exp(4) * 1.5**2 / s * np.exp(-0.5 / s)
    assert out.responsibilities[0] == 0
    assert out.responsibilities[1] / out.null_weight == pytest.approx(odds * 0.9, rel=0.02)
    assert out.responsibilities[1] > 0.85
    assert 0 < out.posterior.means[0, 0] < 1
    d0 = build("decoder", "D0")
    out = fusion("F0", gate=1.0).update(prior, d0.decode(c, prior), make_context(c))
    assert out.posterior.means[0, 0] > 15  # ungated top-1 jumps to the wrong place
    out = fusion("F0").update(prior, d0.decode(c, prior), make_context(c))
    assert not out.accepted


def test_responsibilities_are_left_out_when_rows_are_not_candidates():
    c = make_candidates([[0, 0], [1, 0]])
    z = Belief.single([0.5, 0], np.eye(2))
    assert len(fusion("F1").update(prior_at(), z, make_context(c)).responsibilities) == 0


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("mode", MODES)
def test_covariance_stays_positive_definite_under_stress(rule, mode):
    rng = np.random.default_rng(11)
    f = fusion(rule, correlation=mode, gate=1.0)
    for i in range(400):
        d, h = 2 + i % 2, int(rng.integers(1, 6))
        prior = Belief.single(rng.uniform(-3, 3, 3), random_spd(rng, 3))
        w = rng.dirichlet(np.ones(h + 1))
        z = Belief(
            rng.uniform(-3, 3, (h, d)) * 10 ** rng.uniform(-1, 2),
            np.array([random_spd(rng, d) for _ in range(h)]), w[:h], float(w[h]),
        )
        out = f.update(prior, z, make_context())
        cov = out.posterior.covs[0]
        assert np.array_equal(cov, cov.T)
        assert np.linalg.eigvalsh(cov).min() > 0
        assert -np.pi <= out.posterior.means[0, 2] < np.pi


def test_a_perfectly_known_start_pose_is_accepted():
    """Runs start at exactly (0, 0, 0), possibly with zero covariance."""
    prior = Belief.single(np.zeros(3), np.zeros((3, 3)))
    for rule in RULES:
        for mode in MODES:
            out = fusion(rule, correlation=mode).update(
                prior, Belief.single([0.1, 0.1], np.eye(2)), make_context()
            )
            np.testing.assert_allclose(out.posterior.means[0], 0, atol=1e-12)


def test_bad_parameters_are_rejected():
    for bad in ({"gate": 0.0}, {"correlation": "maybe"}, {"inflation": 0.5}):
        with pytest.raises(ValueError):
            fusion("F0", **bad)
    with pytest.raises(ValueError):
        fusion("F1", area=0.0)
    two = Belief(np.zeros((2, 3)), np.tile(np.eye(3), (2, 1, 1)), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        fusion("F1").update(two, Belief.single([0, 0], np.eye(2)), make_context())


def test_f1_does_not_move_while_null_holds_the_majority():
    prior = Belief.single(np.zeros(3), np.eye(3))
    area = 2 * np.pi * 2.0  # 1 / area is then the density at zero residual with S = P + R = 2 I
    for weight, moves in ((0.45, False), (0.55, True)):
        z = Belief(np.zeros((1, 2)), np.eye(2)[None], np.array([weight]), 1 - weight)
        spec = {"name": "F1", "correlation": "none", "area": area}
        out = build("fusion", spec).update(prior, z, make_context())
        assert out.null_weight == pytest.approx(1 - weight)
        assert out.accepted is moves and (out.posterior is prior) is not moves
        assert build("fusion", {**spec, "max_null": 1.0}).update(prior, z, make_context()).accepted
