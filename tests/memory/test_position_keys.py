import numpy as np
import pytest

from deadrecall.contracts import Belief, MemoryEntry
from deadrecall.memory.encoding import encode, encode_uncertain, frequencies
from deadrecall.memory.position_keys import expected_kernel
from deadrecall.registry import build

LOOK = np.eye(8)[0]


def prior(x, y, sigma):
    return Belief.single([x, y, 0.0], np.diag([sigma**2, sigma**2, 0.01]))


def memory(key, positions, looks=None, sigma=0.1):
    m = build("memory", {"name": "standard", "key": key})
    m.apply_corrections({0: np.zeros(3)})
    for i, (x, y) in enumerate(positions):
        look = LOOK if looks is None else looks[i]
        m.write(MemoryEntry(i, look, 0, np.array([x, y, 0.0]), sigma**2 * np.eye(3), float(i)))
    return m


def test_expected_kernel_matches_the_attenuated_code():
    rng = np.random.default_rng(0)
    w = frequencies(200_000, 5.0, 0)
    mean, cov = np.array([4.0, -2.0]), np.array([[20.0, 6.0], [6.0, 9.0]])
    x = mean + rng.normal(scale=6, size=(10, 2))
    np.testing.assert_allclose(
        encode(x, w) @ encode_uncertain(mean, cov, w), expected_kernel(x, mean, cov, 5.0), atol=0.01
    )


@pytest.mark.parametrize("key", ["K2", "K3", "K4", {"name": "K4", "rank": "expected"}, "K5"])
def test_position_separates_two_look_alikes(key):
    m = memory(key, [(0, 0), (60, 0)])
    for x, want in ((1.0, 0), (59.0, 1)):
        assert m.query(LOOK, prior(x, 0, 1.0), 1, np.inf).ids.tolist() == [want]


def test_wide_prior_hands_control_to_appearance_in_k3_but_not_k2():
    # The right look is 40 m from the prior mean, a weaker look sits exactly on it.
    other = np.array([0.8, 0.6, 0, 0, 0, 0, 0, 0])
    where, looks = [(40, 0), (0, 0)], [LOOK, other]
    p = prior(0, 0, 40.0)
    assert memory("K2", where, looks).query(LOOK, p, 1, np.inf).ids[0] == 1
    assert memory("K3", where, looks).query(LOOK, p, 1, np.inf).ids[0] == 0
    assert memory("K5", where, looks).query(LOOK, p, 1, np.inf).ids[0] == 0


def test_k3_uses_every_component_of_the_prior():
    m = memory({"name": "K3", "m": 2048}, [(0, 0), (60, 0), (30, 0)])
    cov = np.tile(np.eye(3), (2, 1, 1))
    two = Belief(np.array([[0.0, 0, 0], [60.0, 0, 0]]), cov, np.array([0.5, 0.5]))
    assert set(m.query(LOOK, two, 2, np.inf).ids) == {0, 1}


def test_k5_drops_entries_outside_the_gate():
    m = memory("K5", [(0, 0), (60, 0)])
    assert m.query(LOOK, prior(0, 0, 1.0), 10, np.inf).ids.tolist() == [0]
    assert len(m.query(LOOK, prior(500, 0, 1.0), 10, np.inf)) == 0


def test_k1_goes_stale_when_the_map_grows_and_k2_does_not():
    xs = [(float(x), 0.0) for x in range(0, 200, 5)]
    for key, stale in (("K1", True), ("K2", False)):
        m = memory({"name": key, "weight": 1.0}, sorted(xs, reverse=True))
        hit = [m.query(LOOK, prior(x, y, 0.1), 1, np.inf).poses[0, 0] == x for x, y in xs]
        assert np.mean(hit) == 1.0
        m.write(MemoryEntry(999, -LOOK, 0, np.array([300.0, 0, 0]), np.eye(3), 999.0))
        hit = [m.query(LOOK, prior(x, y, 0.1), 1, np.inf).poses[0, 0] == x for x, y in xs]
        assert (np.mean(hit) < 0.3) if stale else (np.mean(hit) == 1.0)
