import numpy as np
import pytest
from estimation_toys import LogLinear, make_candidates

from deadrecall.contracts import Belief, Decoder
from deadrecall.registry import build

PRIOR = Belief.single(np.zeros(3), np.eye(3))
NAMES = ["D0", "D1", "D3"]


def decoder(name, model=None, **kw):
    return build("decoder", {"name": name, **kw}, appearance_model=model or LogLinear())


@pytest.mark.parametrize("name", NAMES)
def test_shape_protocol_and_empty(name):
    d = decoder(name)
    assert isinstance(d, Decoder)
    assert d.decode(make_candidates([[1, 2], [30, 4]]), PRIOR).dim == 2
    empty = d.decode(make_candidates([]), PRIOR)
    assert empty.null_weight == 1.0 and len(empty.weights) == 0


@pytest.mark.parametrize("name", NAMES)
def test_the_prior_is_not_multiplied_in(name):
    c = make_candidates([[1, 2], [30, 4]], [0.9, 0.8])
    far = Belief.single(np.array([500.0, -500.0, 1.0]), np.eye(3) * 0.01)
    a, b = decoder(name).decode(c, PRIOR), decoder(name).decode(c, far)
    for x, y in ((a.means, b.means), (a.covs, b.covs), (a.weights, b.weights)):
        np.testing.assert_array_equal(x, y)
    assert a.null_weight == b.null_weight


@pytest.mark.parametrize("name", NAMES)
def test_one_candidate_by_hand(name):
    m = decoder(name, sigma_place=2.0).decode(make_candidates([[3, 4]], cov=0.5), PRIOR)
    np.testing.assert_allclose(m.means, [[3, 4]])
    np.testing.assert_allclose(m.covs[0], np.eye(2) * 4.5)
    if name == "D3":
        place = 0.9 * np.exp(10 * 0.4)  # (1 - null_prior) / 1 * ratio(0.9)
        assert m.null_weight == pytest.approx(0.1 / (0.1 + place))
    else:
        assert m.null_weight == 0


def test_two_look_alikes_d1_invents_a_place_and_d3_does_not():
    places = np.array([[0.0, 0.0], [40.0, 0.0]])
    c = make_candidates(places)
    d1 = decoder("D1").decode(c, PRIOR)
    np.testing.assert_allclose(d1.means, [[20, 0]])  # nobody has ever been here
    assert d1.covs[0, 0, 0] > 400  # but the default admits it
    bold = decoder("D1", include_spread=False).decode(c, PRIOR)
    assert bold.covs[0, 0, 0] == pytest.approx(0.1 + 1.5**2)

    d3 = decoder("D3").decode(c, PRIOR)
    np.testing.assert_allclose(d3.means, places)
    assert d3.weights[0] == pytest.approx(d3.weights[1])


def test_ten_neighbours_of_one_place_count_once():
    one = make_candidates([[5, 5], [60, 0]], n_searched=100)
    ten = make_candidates([[5, 5]] * 10 + [[60, 0]], n_searched=100)
    a, b = decoder("D3").decode(one, PRIOR), decoder("D3").decode(ten, PRIOR)
    # Only the bookkeeping for unretrieved entries may differ: 98 of them against 89.
    assert b.weights[0] / b.weights[10] == pytest.approx(1.0)
    assert b.weights[1:10].sum() == 0
    np.testing.assert_allclose(b.means[0], a.means[0])
    np.testing.assert_allclose(b.covs[0], a.covs[0])  # not divided by ten
    assert b.weights[0] == pytest.approx(a.weights[0], rel=0.05)


def test_merging_does_not_chain_along_a_path():
    path = np.column_stack([np.arange(0, 20, 1.0), np.zeros(20)])
    m = decoder("D3").decode(make_candidates(path), PRIOR)
    used = m.means[m.weights > 0]
    assert len(used) >= 5
    assert all(np.linalg.norm(path - u, axis=1).min() < 1.0 for u in used)
    assert m.covs[:, 0, 0].max() < 0.1 + 1.5**2 + 3.0**2


def test_missing_look_alikes_feed_the_null():
    """Ten retrieved out of 120 equal look-alikes: the right one is probably not among them."""
    grid = np.array([[20.0 * i, 0.0] for i in range(10)])

    class Flat(LogLinear):
        def log_ratio(self, similarity):
            return np.full(len(similarity), np.log(400 / 120))

    b = decoder("D3", model=Flat()).decode(make_candidates(grid, n_searched=400), PRIOR)
    # Exact: 0.9 * 10/120 for the retrieved against 0.1 + 0.9 * 110/120 for the rest.
    retrieved = 0.9 * 10 / 120
    assert b.weights.sum() == pytest.approx(retrieved / (0.1 + 0.9), rel=0.1)


def test_weights_follow_the_ratio_and_weak_looks_are_null():
    m = decoder("D3").decode(make_candidates([[0, 0], [50, 0]], [0.9, 0.7]), PRIOR)
    assert m.weights[0] / m.weights[1] == pytest.approx(np.exp(2.0))
    novel = decoder("D3").decode(make_candidates([[0, 0], [50, 0]], [0.1, 0.0]), PRIOR)
    assert novel.null_weight > 0.8


def test_d3_refuses_to_guess_without_a_model():
    with pytest.raises(ValueError):
        build("decoder", "D3")
    build("decoder", "D0")


def test_random_stress_is_finite_and_positive_definite():
    rng = np.random.default_rng(6)
    for _ in range(300):
        k = int(rng.integers(1, 12))
        c = make_candidates(
            rng.uniform(-50, 50, (k, 2)) * rng.choice([0.01, 1]),
            rng.uniform(-1, 1, k),
            cov=10 ** rng.uniform(-6, 3),
            n_searched=int(rng.integers(0, 500)),
        )
        for name in NAMES:
            m = build("decoder", name, appearance_model=LogLinear(60.0))
            b = m.decode(c, PRIOR)
            assert np.linalg.eigvalsh(b.covs).min() > 0
