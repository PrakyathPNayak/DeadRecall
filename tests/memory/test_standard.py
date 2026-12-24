import numpy as np
import pytest

from deadrecall.contracts import Belief, Memory, MemoryEntry, compose
from deadrecall.memory.keys import Key
from deadrecall.registry import build, register

PRIOR = Belief.single(np.zeros(3), np.eye(3))
ALL = np.inf


def unit(rng, d=8):
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def entry(i, a, submap=0, pose=(1.0, 2.0, 0.5), t=None, cov=None):
    return MemoryEntry(i, a, submap, np.array(pose), np.eye(3) if cov is None else cov,
                       float(i if t is None else t))


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def memory():
    m = build("memory", "standard")
    m.apply_corrections({0: np.zeros(3)})
    return m


def test_implements_the_protocol(memory):
    assert isinstance(memory, Memory)


def test_empty_memory_and_everything_excluded(memory, rng):
    c = memory.query(unit(rng), PRIOR, 10, ALL)
    assert len(c) == 0 and c.poses.shape == (0, 3) and c.covs.shape == (0, 3, 3)
    memory.write(entry(0, unit(rng), t=50.0))
    c = memory.query(unit(rng), PRIOR, 10, 49.0)
    assert len(c) == 0 and c.n_searched == 0 and c.covs.shape == (0, 3, 3)


def test_k_larger_than_memory_and_k_zero(memory, rng):
    for i in range(3):
        memory.write(entry(i, unit(rng)))
    assert len(memory.query(unit(rng), PRIOR, 10, ALL)) == 3
    assert len(memory.query(unit(rng), PRIOR, 0, ALL)) == 0


def test_never_returns_entries_after_the_cutoff(memory, rng):
    for i in range(100):
        memory.write(entry(i, unit(rng)))
    for cutoff in (0.0, 13.0, 57.5):
        c = memory.query(unit(rng), PRIOR, 100, cutoff)
        assert c.written_at.max() <= cutoff and len(c) == c.n_searched == int(cutoff) + 1


def test_similarity_is_the_cosine_and_order_is_best_first(memory, rng):
    vectors = [unit(rng) for _ in range(50)]
    for i, v in enumerate(vectors):
        memory.write(entry(i, v))
    q = unit(rng)
    c = memory.query(q, PRIOR, 10, ALL)
    np.testing.assert_allclose(c.similarity, [vectors[i] @ q for i in c.ids], atol=1e-6)
    np.testing.assert_allclose(c.scores, c.similarity, atol=1e-6)
    assert c.ids.tolist() == np.argsort([-(v @ q) for v in vectors])[:10].tolist()


def test_poses_are_in_the_world_frame(memory, rng):
    submap = np.array([10.0, -4.0, 1.2])
    memory.apply_corrections({3: submap})
    a = unit(rng)
    memory.write(entry(0, a, submap=3))
    c = memory.query(a, PRIOR, 1, ALL)
    np.testing.assert_allclose(c.poses[0], compose(submap, np.array([1.0, 2.0, 0.5])))
    assert c.submap_ids.tolist() == [3]


def test_m0_moves_nothing_already_written_but_places_new_entries(memory, rng):
    a, b = unit(rng), unit(rng)
    memory.write(entry(0, a))
    before = memory.query(a, PRIOR, 1, ALL).poses[0]
    stats = memory.apply_corrections({0: np.array([100.0, 0.0, 0.0])})
    assert stats.n_moved == 0 and stats.n_reindexed == 0
    np.testing.assert_array_equal(memory.query(a, PRIOR, 1, ALL).poses[0], before)
    memory.write(entry(1, b))
    assert memory.query(b, PRIOR, 1, ALL).poses[0, 0] == pytest.approx(101.0)


def test_bad_writes_are_rejected_and_leave_memory_unchanged(memory, rng):
    a = unit(rng)
    memory.write(entry(0, a))
    bad = [entry(0, a), entry(1, 2 * a), entry(1, unit(rng, 5)), entry(1, a, t=np.nan),
           entry(1, a, pose=(np.nan, 0, 0)), entry(1, a, cov=np.eye(2))]
    for e in bad:
        with pytest.raises(ValueError):
            memory.write(e)
    with pytest.raises(KeyError):
        memory.write(entry(1, a, submap=99))
    assert len(memory) == 1 and len(memory.query(a, PRIOR, 10, ALL)) == 1


def test_memory_keeps_private_copies(memory, rng):
    a = unit(rng)
    e = entry(0, a.copy())
    memory.write(e)
    e.appearance[:], e.pose_in_submap[:], e.cov[:] = 0, 99, 99
    c = memory.query(a, PRIOR, 1, ALL)
    c.poses[:], c.covs[:] = -1, -1
    again = memory.query(a, PRIOR, 1, ALL)
    assert again.similarity[0] == pytest.approx(1.0)
    np.testing.assert_allclose(again.poses[0], [1.0, 2.0, 0.5])
    np.testing.assert_array_equal(again.covs[0], np.eye(3))


@register("key", "test-nearest-rerank")
class NearestRerank(Key):
    """A K4-shaped key defined outside the package: over-fetch, then rank by distance."""

    uses_position = False

    def encode_entry(self, entry, pose):
        return entry.appearance

    def encode_query(self, appearance, prior):
        return appearance

    def n_fetch(self, k):
        return 50

    def rescore(self, candidates, appearance, prior):
        return -np.linalg.norm(candidates.poses[:, :2] - prior.means[0, :2], axis=1)


def test_a_reranking_key_plugs_in_without_edits(rng):
    m = build("memory", {"name": "standard", "key": "test-nearest-rerank"})
    m.apply_corrections({0: np.zeros(3)})
    for i in range(40):
        m.write(entry(i, unit(rng), pose=(40.0 - i, 0.0, 0.0)))
    q = unit(rng)
    c = m.query(q, PRIOR, 5, ALL)
    assert c.ids.tolist() == [39, 38, 37, 36, 35]
    assert (np.diff(c.scores) <= 0).all() and not np.allclose(c.scores, c.similarity)
