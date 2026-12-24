"""Tiny helpers for the estimation tests. Nothing here comes from world/ or arena/."""

import numpy as np

from deadrecall.contracts import Candidates, StepContext


class LogLinear:
    """Stand-in appearance model: log ratio = slope * (similarity - centre)."""

    def __init__(self, slope=10.0, centre=0.5):
        self.slope, self.centre = slope, centre

    def fit(self, same, different):
        return self

    def log_ratio(self, similarity):
        return self.slope * (np.asarray(similarity, float) - self.centre)


def make_candidates(xy, similarity=None, cov=0.1, n_searched=None):
    xy = np.asarray(xy, float).reshape(-1, 2)
    k = len(xy)
    sim = np.full(k, 0.9) if similarity is None else np.asarray(similarity, float)
    return Candidates(
        ids=np.arange(k),
        scores=sim.copy(),
        similarity=sim,
        poses=np.column_stack([xy, np.zeros(k)]),
        covs=np.tile(np.eye(3) * cov, (k, 1, 1)),
        submap_ids=np.zeros(k, np.int64),
        written_at=np.zeros(k),
        n_searched=k if n_searched is None else n_searched,
    )


def make_context(candidates=None, moved=0.0):
    return StepContext(
        t=0.0,
        candidates=make_candidates(np.zeros((0, 2))) if candidates is None else candidates,
        submap_id=0,
        submap_poses={0: np.zeros(3)},
        odom_delta=np.array([moved, 0.0, 0.0]),
        odom_cov=np.eye(3) * 1e-4,
    )


def random_spd(rng, dim, low=-3, high=3):
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    a = (q * 10.0 ** rng.uniform(low, high, dim)) @ q.T
    return 0.5 * (a + a.T)
