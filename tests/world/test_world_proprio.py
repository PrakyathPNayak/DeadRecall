"""wheel_gyro: arithmetic, statelessness, and noise verified against the injected errors.

Statistical tests use seeds 300-599. The one approximation constant, ``scale_length``, was chosen
while looking at seeds 0-299.
"""

import numpy as np
import pytest
from odometry_reference import exact_covariance, nees

from deadrecall.contracts import Belief, ProprioModel, ProprioSamples, compose, wrap_angle
from deadrecall.registry import build
from deadrecall.world.proprio import dead_reckon

SEEDS = range(300, 600)
NOMINAL = {"sigma_v": 0.05, "sigma_omega": 0.003, "sigma_bias": 1.5e-6, "sigma_scale": 0.01}


def make(seed=0, **params):
    return build("world", {"name": "fig8", "obs_every": 50, "dim": 2, **params}).generate(seed)


def model(**params):
    return build("proprio", {"name": "wheel_gyro", "nominal": NOMINAL, **params})


def cut(log, a, b):
    return ProprioSamples(log.t[a:b], log.v[a:b], log.omega[a:b])


def test_parameters_come_from_nominal_and_explicit_ones_win():
    m = model(sigma_v=0.2)
    assert isinstance(m, ProprioModel)
    assert (m.sigma_v, m.sigma_omega) == (0.2, 0.003)
    with pytest.raises(ValueError):
        build("proprio", {"name": "wheel_gyro", "sigma_v": 0.1})


def test_without_noise_dead_reckoning_is_the_truth():
    log, truth = make(drift=0.0)
    track = dead_reckon(log, index=np.arange(len(log.t)))
    np.testing.assert_allclose(track.means[:, :2], truth.poses[:, :2], atol=1e-3)
    assert np.abs(wrap_angle(track.means[:, 2] - truth.poses[:, 2])).max() < 1e-6
    assert (track.covs == 0).all()


def test_predict_does_not_depend_on_batching_and_keeps_no_state():
    log, _ = make()
    m = model()
    whole = m.predict(Belief.single(np.zeros(3), np.zeros((3, 3))), cut(log, 0, 3000), log.dt)
    b = Belief.single(np.zeros(3), np.zeros((3, 3)))
    for a in range(0, 3000, 5):
        b = m.predict(b, cut(log, a, a + 5), log.dt)
        m.predict(Belief.nothing(3), cut(log, a, a + 5), log.dt)
        m.predict(Belief.single(np.ones(3), np.eye(3)), cut(log, a, a + 5), log.dt)
    np.testing.assert_allclose(b.means, whole.means, atol=1e-8)
    np.testing.assert_allclose(b.covs, whole.covs, rtol=1e-8)
    track = dead_reckon(log, m, index=[2999])
    np.testing.assert_allclose(track.covs, whole.covs, rtol=1e-12)
    np.testing.assert_allclose(track.means, whole.means, atol=1e-12)


def test_components_move_rigidly_and_independently():
    log, _ = make()
    m, rng = model(), np.random.default_rng(0)
    root = rng.normal(size=(6, 3, 3))
    b = Belief(rng.normal(size=(6, 3)), root @ root.transpose(0, 2, 1), np.full(6, 0.15), 0.1)
    out = m.predict(b, cut(log, 7000, 7050), log.dt)
    np.testing.assert_array_equal(out.weights, b.weights)
    assert out.null_weight == b.null_weight
    zero = Belief.single(np.zeros(3), np.zeros((3, 3)))
    step = m.predict(zero, cut(log, 7000, 7050), log.dt).means[0]
    for h in range(6):
        alone = m.predict(Belief.single(b.means[h], b.covs[h]), cut(log, 7000, 7050), log.dt)
        np.testing.assert_allclose(out.means[h], alone.means[0], atol=1e-12)
        np.testing.assert_allclose(out.covs[h], alone.covs[0], rtol=1e-9)
        np.testing.assert_allclose(out.means[h], compose(b.means[h], step), atol=1e-9)


def test_covariance_stays_symmetric_and_positive_definite_after_fixes():
    log, _ = make()
    m = model(sigma_bias=1e-4)  # exaggerated, so that the approximated term dominates
    b = Belief.single(np.zeros(3), np.zeros((3, 3)))
    for i, a in enumerate(range(0, len(log.t) - 50, 50)):
        b = m.predict(b, cut(log, a, a + 50), log.dt)
        assert np.linalg.eigvalsh(b.covs[0]).min() > 0
        np.testing.assert_array_equal(b.covs[0], b.covs[0].T)
        if i % 7 == 0:  # a position fix with 1 m of noise
            p = b.covs[0]
            gain = p[:, :2] @ np.linalg.inv(p[:2, :2] + np.eye(2))
            p = p - gain @ p[:2]
            b = Belief.single(b.means[0], 0.5 * (p + p.T))


def odometry(seeds, **params):
    """First log, path (N, 3), and v and omega (N, seeds). Appearance is cut to a minimum."""
    worlds = [make(s, obs_every=5000, **params) for s in seeds]
    v = np.stack([log.v for log, _ in worlds], axis=1)
    omega = np.stack([log.omega for log, _ in worlds], axis=1)
    return worlds[0][0], worlds[0][1].poses, v, omega


@pytest.fixture(scope="module")
def runs():
    return odometry(SEEDS)


def consistency(runs, start, stop):
    """Mean NEES over seeds, with the exact covariance and with the one from wheel_gyro."""
    log, path, v, omega = runs
    first = np.zeros(3) if start == 0 else path[start - 1]
    n = v.shape[1]
    means, covs = model().propagate(
        np.tile(first, (n, 1)), np.zeros((n, 3, 3)),
        log.t[start:stop], v[start:stop], omega[start:stop], log.dt,
    )
    error = means[0] - path[stop - 1]
    exact = exact_covariance(path, log.t, log.dt, NOMINAL, start, stop)
    return nees(error, exact).mean(), nees(error, covs[0]).mean()


# (start, length) in samples of 0.1 m: whole runs, then windows that start mid-run with P = 0.
FULL = [(0, 944), (0, 3000), (0, 6293), (0, 12000), (0, 17000), (0, 18879)]
WINDOWS = [(s, n) for s in (944, 7551, 15103) for n in (100, 500, 1000, 3000)]


@pytest.mark.parametrize(("start", "length"), FULL + WINDOWS)
def test_noise_matches_the_predicted_covariance(runs, start, length):
    exact, approx = consistency(runs, start, start + length)
    print(f"start {start / 10:6.0f} m, length {length / 10:6.1f} m: "
          f"NEES exact {exact:.2f}, wheel_gyro {approx:.2f} (ideal 3)")
    # The mean of 300 chi-square(3) values has standard deviation sqrt(6 / 300) = 0.14.
    assert abs(exact - 3) < 0.57  # the simulator injects what it claims, to 4 sigma
    assert 1.8 < approx < 4.0  # the 3D approximation: loose by design, see the module docstring


@pytest.mark.parametrize("source", ["sigma_v", "sigma_omega", "sigma_bias", "sigma_scale"])
def test_each_noise_source_alone_has_the_predicted_variance(source):
    """The sources are mixed above, where gyro white noise could hide an error in the others."""
    nominal = {k: (x if k == source else 0.0) for k, x in NOMINAL.items()}
    log, path, v, omega = odometry(SEEDS, **nominal)
    stops = np.array([1500, 12000, 17000])  # near a lobe tip, and later; no closed lap
    n = v.shape[1]
    means, covs = build("proprio", {"name": "wheel_gyro", "nominal": nominal}).propagate(
        np.zeros((n, 3)), np.zeros((n, 3, 3)), log.t, v, omega, log.dt, stops - 1
    )
    for i, stop in enumerate(stops):
        error = means[i] - path[stop - 1]
        error[:, 2] = wrap_angle(error[:, 2])
        exact = np.diag(exact_covariance(path, log.t, log.dt, nominal, 0, stop))
        position = (error[:, :2] ** 2).sum(axis=1).mean() / exact[:2].sum()
        approx = covs[i, :, [0, 1], [0, 1]].sum(axis=0).mean() / exact[:2].sum()
        print(f"{source} alone, {stop / 10:.0f} m: position variance over exact: "
              f"measured {position:.2f}, wheel_gyro {approx:.2f}")
        # The ratio has standard deviation sqrt(2 / 300) = 0.08 at worst; allow four.
        assert abs(position - 1) < 0.33
        if exact[2] > 0:
            assert abs((error[:, 2] ** 2).mean() / exact[2] - 1) < 0.33
        else:
            assert np.abs(error[:, 2]).max() < 1e-6


def filter_with_fixes(runs, every, sigma):
    """A Kalman filter given independent position fixes. NEES (K, seeds) just before each fix."""
    log, path, v, omega = runs
    n, rng, m = v.shape[1], np.random.default_rng(0), model()
    mean, cov, out = np.zeros((n, 3)), np.zeros((n, 3, 3)), []
    for a in range(0, len(log.t) - every + 1, every):
        b = a + every
        means, covs = m.propagate(mean, cov, log.t[a:b], v[a:b], omega[a:b], log.dt)
        mean, cov = means[0], covs[0]
        out.append(nees(mean - path[b - 1], cov))
        gain = cov[:, :, :2] @ np.linalg.inv(cov[:, :2, :2] + sigma**2 * np.eye(2))
        fix = path[b - 1, :2] + sigma * rng.normal(size=(n, 2))
        mean = mean + (gain @ (fix - mean[:, :2])[..., None])[..., 0]
        cov = cov - gain @ cov[:, :2]
        cov = 0.5 * (cov + cov.transpose(0, 2, 1))
    return np.array(out)


@pytest.mark.parametrize("every", [200, 1000])
def test_covariance_is_usable_in_a_filter_with_position_fixes(runs, every):
    """The way the estimator uses the model: predict, correct, repeat, for a whole run."""
    values = filter_with_fixes(runs, every, sigma=1.5)
    over = (values > 11.345).mean()  # 1% expected
    print(f"fix every {every / 10:.0f} m: NEES before the fix {values.mean():.2f} (ideal 3), "
          f"worst time {values.mean(axis=1).max():.2f}, beyond the 99% bound {over:.1%}")
    assert 1.8 < values.mean() < 4.0


def test_heading_variance_of_dead_reckoning_is_exact(runs):
    log, path, *_ = runs
    track = dead_reckon(log, model(), index=[999, 9999, 18878])
    for k, cov in zip(track.index, track.covs, strict=True):
        exact = exact_covariance(path, log.t, log.dt, NOMINAL, 0, k + 1)
        assert cov[2, 2] == pytest.approx(exact[2, 2], rel=1e-9)


def check_drift(label, log, path, v, omega):
    """Pilot A has 10 m. Each seed's error over time is summarised as RMS, mean and median."""
    n, at = v.shape[1], np.arange(49, len(log.t), 50)
    means, _ = model().propagate(
        np.zeros((n, 3)), np.zeros((n, 3, 3)), log.t, v, omega, log.dt, at
    )
    error = np.linalg.norm(means[..., :2] - path[at, None, :2], axis=2)
    drift = np.stack([np.sqrt((error**2).mean(axis=0)), error.mean(axis=0),
                      np.median(error, axis=0)])
    print(f"seeds {label}: median over seeds of RMS, mean, median error: "
          f"{np.median(drift, axis=1).round(1)} m, worst seed {drift.max(axis=1).round(1)} m")
    assert 8 < np.median(drift[0]) < 12


def test_drift_is_near_ten_metres_on_the_tuning_seeds():
    check_drift("1000-1019", *odometry(range(1000, 1020)))


def test_drift_is_near_ten_metres_on_other_seeds(runs):
    check_drift("300-599", *runs)


def test_the_worst_tuning_seed_is_a_rare_draw_not_a_fault():
    log, truth = make(1014)
    clean, _ = make(1014, drift=0.0)
    # Heading error from gyro white noise and bias together, in standard deviations.
    total = (log.omega - clean.omega).sum() * log.dt
    exact = exact_covariance(truth.poses, log.t, log.dt, NOMINAL, 0, len(log.t))
    z = total / np.sqrt(exact[2, 2])
    print(f"seed 1014: final heading error is {z:.1f} standard deviations")
    assert 3 < abs(z) < 4.5
