import numpy as np
import pytest

from deadrecall.memory.exact import ExactIndex


def naive(live, q, k, cutoff):
    rows = [(-float(np.dot(v, q)), i) for i, (v, t) in live.items() if t <= cutoff]
    return [i for _, i in sorted(rows)[:k]], len(rows)


def test_matches_naive_search_through_random_adds_and_deletes():
    # Small integer vectors make float32 products exact and ties common.
    rng = np.random.default_rng(0)
    index, live, next_id = ExactIndex(capacity=4), {}, 0
    for step in range(1500):
        if live and rng.random() < 0.4:
            victim = int(rng.choice(list(live)))
            index.delete(victim)
            old = live.pop(victim)
            if rng.random() < 0.5:  # move it: same id, new vector
                v = rng.integers(-3, 4, 6).astype(np.float32)
                index.add(victim, v, old[1])
                live[victim] = (v, old[1])
        else:
            v = rng.integers(-3, 4, 6).astype(np.float32)
            index.add(next_id, v, float(step))
            live[next_id] = (v, float(step))
            next_id += 1
        q = rng.integers(-3, 4, 6).astype(np.float32)
        k, cutoff = int(rng.integers(0, 12)), float(rng.uniform(0, step + 1))
        ids, n = naive(live, q, k, cutoff)
        hits = index.search(q, k, cutoff)
        assert hits.ids.tolist() == ids and hits.n_eligible == n
        assert len(index) == len(live)
        assert (np.diff(hits.scores) <= 0).all()


def test_buffer_does_not_grow_under_delete_and_readd():
    index = ExactIndex(capacity=64)
    v = np.ones(4, np.float32)
    for i in range(30):
        index.add(i, v, 0.0)
    for _ in range(200):
        for i in range(30):
            index.delete(i)
            index.add(i, v, 0.0)
    assert index.capacity == 64 and len(index) == 30


def test_rejects_bad_input():
    index = ExactIndex()
    index.add(1, np.ones(3), 0.0)
    with pytest.raises(ValueError):
        index.add(1, np.ones(3), 0.0)
    with pytest.raises(ValueError):
        index.add(2, np.ones(4), 0.0)
    with pytest.raises(ValueError):
        index.add(2, np.array([1, np.nan, 0]), 0.0)
    with pytest.raises(KeyError):
        index.delete(7)
    assert len(index) == 1


def test_search_on_empty_index():
    hits = ExactIndex().search(np.ones(3), 5)
    assert len(hits.ids) == 0 and hits.n_eligible == 0
