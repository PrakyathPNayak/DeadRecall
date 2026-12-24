import numpy as np
import pytest

from deadrecall.memory.encoding import encode, encode_uncertain, frequencies, translate


def test_frequencies_are_frozen_seeded_and_metric():
    w = frequencies(4096, 5.0, seed=1)
    np.testing.assert_array_equal(w, frequencies(4096, 5.0, seed=1))
    assert w.std() == pytest.approx(1 / 5.0, rel=0.03)
    with pytest.raises(ValueError):
        w[0, 0] = 1.0
    with pytest.raises(ValueError):
        frequencies(8, 0.0, seed=1)


def test_codes_have_unit_norm():
    x = np.random.default_rng(0).uniform(-500, 500, (100, 2))
    np.testing.assert_allclose(np.linalg.norm(encode(x, frequencies(64, 3.0, 0)), axis=1), 1)


@pytest.mark.parametrize("m", [32, 128, 512])
def test_kernel_is_unbiased_with_the_documented_noise(m):
    """Over draws of W: mean k, standard deviation (1 - k^2) / sqrt(2m)."""
    scale, n = 4.0, 3000
    for r in (1.0, 4.0, 60.0):
        d = np.array([r, 0.0])
        got = np.array(
            [encode(d, w) @ encode(np.zeros(2), w)
             for w in (frequencies(m, scale, s) for s in range(n))]
        )
        k = np.exp(-(r**2) / (2 * scale**2))
        sd = (1 - k**2) / np.sqrt(2 * m)
        assert abs(got.mean() - k) < 5 * sd / np.sqrt(n)
        assert got.std() == pytest.approx(sd, rel=0.08)


def test_attenuation_is_the_monte_carlo_mean():
    rng = np.random.default_rng(3)
    w = frequencies(48, 5.0, 2)
    mean, cov = np.array([12.0, -7.0]), np.array([[9.0, 4.0], [4.0, 6.0]])
    n = 200_000
    mc = encode(rng.multivariate_normal(mean, cov, n), w).mean(axis=0)
    # Each coordinate is bounded by 1/sqrt(m), so its standard error is at most this.
    tol = 5 / np.sqrt(48) / np.sqrt(n)
    np.testing.assert_allclose(encode_uncertain(mean, cov, w), mc, atol=tol)


def test_attenuation_limits():
    w = frequencies(64, 5.0, 0)
    x = np.array([3.0, 4.0])
    np.testing.assert_allclose(encode_uncertain(x, np.zeros((2, 2)), w), encode(x, w))
    norms = [np.linalg.norm(encode_uncertain(x, s**2 * np.eye(2), w)) for s in (0, 1, 5, 20, 200)]
    assert all(a > b for a, b in zip(norms, norms[1:], strict=False)) and norms[-1] < 0.05


def test_translation_is_a_rotation_per_frequency():
    rng = np.random.default_rng(4)
    w = frequencies(64, 5.0, 0)
    x, d = rng.uniform(-100, 100, (20, 2)), np.array([13.0, -41.0])
    np.testing.assert_allclose(translate(encode(x, w), d, w), encode(x + d, w), atol=1e-12)


def test_rotation_needs_rotated_frequencies_not_a_phase_shift():
    w = frequencies(64, 5.0, 0)
    c, s = np.cos(0.3), np.sin(0.3)
    rot, x = np.array([[c, -s], [s, c]]), np.array([[20.0, 5.0], [-3.0, 11.0]])
    np.testing.assert_allclose(encode(x @ rot.T, w), encode(x, w @ rot), atol=1e-12)
    # One shared phase shift cannot reproduce it for two different points.
    shift = rot @ x[0] - x[0]
    moved = translate(encode(x, w), shift, w)
    np.testing.assert_allclose(moved[0], encode(rot @ x[0], w), atol=1e-12)
    assert moved[1] @ encode(rot @ x[1], w) < 0.9


def test_batched_uncertain_encoding_matches_single():
    rng = np.random.default_rng(5)
    w = frequencies(16, 2.0, 0)
    means = rng.normal(size=(4, 2))
    a = rng.normal(size=(4, 2, 2))
    covs = a @ np.swapaxes(a, 1, 2)
    batch = encode_uncertain(means, covs, w)
    for i in range(4):
        np.testing.assert_allclose(batch[i], encode_uncertain(means[i], covs[i], w))
