"""The ``standard`` memory: a key, an index and an update policy behind the Memory protocol.

    build("memory", {"name": "standard", "key": "K0", "index": "exact", "update": "M0"})

Each part is a name, or a dict with ``name`` and that part's parameters.

``apply_corrections`` must introduce a submap before the first entry is written into it. An unknown
submap is an error, because guessing a frame would store a silently wrong position.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from deadrecall.contracts import Belief, Candidates, MemoryEntry, UpdateStats, wrap_angle
from deadrecall.registry import build, register

UNIT_TOL = 1e-3


def _unit(appearance: np.ndarray) -> np.ndarray:
    a = np.array(appearance, float)
    norm = np.linalg.norm(a)
    if a.ndim != 1 or not abs(norm - 1.0) <= UNIT_TOL:
        raise ValueError(f"appearance must be a unit vector, got shape {a.shape}, norm {norm}")
    return (a / norm).astype(np.float32)


def _array(value: np.ndarray, shape: tuple[int, ...], what: str) -> np.ndarray:
    a = np.array(value, float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{what} must be finite with shape {shape}, got {a}")
    return a


def _pose(value: np.ndarray, what: str) -> np.ndarray:
    p = _array(value, (3,), what)
    p[2] = wrap_angle(p[2])
    return p


@register("memory", "standard")
class StandardMemory:
    def __init__(
        self,
        key: str | dict[str, Any] = "K0",
        index: str | dict[str, Any] = "exact",
        update: str | dict[str, Any] = "M0",
    ) -> None:
        self.key = build("key", key)
        self.policy = build(
            "update", update, key=self.key, make_index=lambda: build("index", index)
        )
        self._dim: int | None = None

    def __len__(self) -> int:
        return len(self.policy.entries)

    def _appearance(self, appearance: np.ndarray) -> np.ndarray:
        a = _unit(appearance)
        if self._dim is not None and len(a) != self._dim:
            raise ValueError(f"appearance has {len(a)} dimensions, memory holds {self._dim}")
        return a

    def write(self, entry: MemoryEntry) -> None:
        if entry.id in self.policy.entries:
            raise ValueError(f"duplicate entry id {entry.id}")
        if entry.submap_id not in self.policy.submap_poses:
            raise KeyError(f"unknown submap {entry.submap_id}: call apply_corrections first")
        if not np.isfinite(entry.written_at):
            raise ValueError("written_at must be finite")
        stored = replace(
            entry,
            id=int(entry.id),
            submap_id=int(entry.submap_id),
            appearance=self._appearance(entry.appearance),
            pose_in_submap=_pose(entry.pose_in_submap, "pose_in_submap"),
            cov=_array(entry.cov, (3, 3), "cov"),
            written_at=float(entry.written_at),
            evidence=dict(entry.evidence),
        )
        self.policy.add(stored)
        self._dim = len(stored.appearance)

    def apply_corrections(self, submap_poses: dict[int, np.ndarray]) -> UpdateStats:
        poses = {int(s): _pose(p, f"pose of submap {s}") for s, p in submap_poses.items()}
        return self.policy.apply_corrections(poses)

    def query(
        self, appearance: np.ndarray, prior: Belief, k: int, exclude_after: float
    ) -> Candidates:
        if k < 0:
            raise ValueError("k must not be negative")
        a = self._appearance(appearance)
        if len(self) == 0:
            return self._pack(a, np.zeros(0, np.int64), np.zeros(0), 0)
        n = max(k, self.key.n_fetch(k)) if k else 0
        found = self._pack(a, *self.policy.search(a, prior, n, exclude_after))
        scores = self.key.rescore(found, a, prior) if len(found) else None
        if scores is None:
            order, scores = slice(k), found.scores
        else:
            scores = np.asarray(scores, float)
            order = np.lexsort((found.ids, -scores))[:k]
            order = order[scores[order] > -np.inf]
        return Candidates(
            ids=found.ids[order],
            scores=scores[order],
            similarity=found.similarity[order],
            poses=found.poses[order],
            covs=found.covs[order],
            submap_ids=found.submap_ids[order],
            written_at=found.written_at[order],
            n_searched=found.n_searched,
        )

    def _pack(self, a: np.ndarray, ids: np.ndarray, scores: np.ndarray, n: int) -> Candidates:
        keys = ids.tolist()
        entries = [self.policy.entries[i] for i in keys]
        # Cosine comes from the stored appearances, never from the index: keys may mix in position.
        stored = np.array([e.appearance for e in entries], float).reshape(len(ids), len(a))
        return Candidates(
            ids=ids,
            scores=scores,
            similarity=np.clip(stored @ a.astype(float), -1.0, 1.0),
            poses=np.array([self.policy.world_pose(i) for i in keys]).reshape(-1, 3),
            covs=np.array([self.policy.world_cov(i) for i in keys]).reshape(-1, 3, 3),
            submap_ids=np.array([e.submap_id for e in entries], np.int64),
            written_at=np.array([e.written_at for e in entries], float),
            n_searched=n,
        )
