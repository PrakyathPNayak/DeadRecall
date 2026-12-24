"""Exact inner-product search: the reference that every other index is tested against.

An index is any plug-in on the ``index`` axis with the methods of ``Index`` below. It knows ids,
vectors and write times, and nothing about poses or appearance.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol

import numpy as np

from deadrecall.registry import register


class Hits(NamedTuple):
    """Search result, best score first."""

    ids: np.ndarray  # (K,) int64
    scores: np.ndarray  # (K,) float64
    n_eligible: int  # live entries that passed the time filter

    @classmethod
    def empty(cls, n_eligible: int = 0) -> Hits:
        return cls(np.zeros(0, np.int64), np.zeros(0), n_eligible)


class Index(Protocol):
    def add(self, id: int, vector: np.ndarray, written_at: float) -> None:
        """A live id is an error. A deleted id may be added again."""
        ...

    def delete(self, id: int) -> None: ...

    def search(self, query: np.ndarray, k: int, exclude_after: float = np.inf) -> Hits:
        """Best ``k`` among entries with ``written_at <= exclude_after``; filter before top-k."""
        ...

    def __len__(self) -> int: ...


@register("index", "exact")
class ExactIndex:
    """Flat float32 matrix. Equal scores are ordered by id.

    The dimension comes from the first vector. Deleting marks the row dead. When the buffer is
    full it is compacted in place if at least a quarter of the rows are dead, and doubled
    otherwise, so ``add`` is amortised O(dim) and delete/re-add cycles do not grow it for ever.
    """

    def __init__(self, capacity: int = 1024) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._capacity = int(capacity)
        self._n = 0  # rows in use, live or dead
        self._row: dict[int, int] = {}  # live id -> row
        self._vectors: np.ndarray | None = None
        self._ids = np.zeros(self._capacity, np.int64)
        self._written = np.zeros(self._capacity)
        self._alive = np.zeros(self._capacity, bool)

    def __len__(self) -> int:
        return len(self._row)

    @property
    def capacity(self) -> int:
        return self._capacity

    def _check(self, vector: np.ndarray) -> np.ndarray:
        v = np.asarray(vector, np.float32)
        if v.ndim != 1 or (self._vectors is not None and v.shape[0] != self._vectors.shape[1]):
            raise ValueError(f"bad vector shape {v.shape}")
        if not np.isfinite(v).all():
            raise ValueError("non-finite vector")
        return v

    def add(self, id: int, vector: np.ndarray, written_at: float) -> None:
        if id in self._row:
            raise ValueError(f"id {id} is already in the index")
        v = self._check(vector)
        if self._vectors is None:
            self._vectors = np.zeros((self._capacity, v.shape[0]), np.float32)
        if self._n == self._capacity:
            self._make_room()
        r = self._n
        self._vectors[r], self._ids[r], self._written[r], self._alive[r] = v, id, written_at, True
        self._row[int(id)] = r
        self._n += 1

    def delete(self, id: int) -> None:
        self._alive[self._row.pop(id)] = False

    def _make_room(self) -> None:
        arrays = ("_vectors", "_ids", "_written", "_alive")
        if self._n - len(self) >= max(1, self._capacity // 4):
            keep = np.flatnonzero(self._alive[: self._n])
            for name in arrays:
                a = getattr(self, name)
                a[: len(keep)] = a[keep]
            self._alive[len(keep) :] = False
            self._n = len(keep)
            self._row = {int(i): r for r, i in enumerate(self._ids[: self._n])}
            return
        self._capacity *= 2
        for name in arrays:
            old = getattr(self, name)
            new = np.zeros((self._capacity, *old.shape[1:]), old.dtype)
            new[: self._n] = old[: self._n]
            setattr(self, name, new)

    def search(self, query: np.ndarray, k: int, exclude_after: float = np.inf) -> Hits:
        if k < 0:
            raise ValueError("k must not be negative")
        q = self._check(query)
        n = self._n
        eligible = self._alive[:n] & (self._written[:n] <= exclude_after)
        n_eligible = int(np.count_nonzero(eligible))
        k = min(int(k), n_eligible)
        if k == 0:
            return Hits.empty(n_eligible)
        scores = self._vectors[:n] @ q
        scores[~eligible] = -np.inf
        # Everything tied with the k-th score is kept until the sort, so ties resolve by id.
        kth = scores[np.argpartition(scores, n - k)[n - k]]
        rows = np.flatnonzero(scores >= kth)
        rows = rows[np.lexsort((self._ids[rows], -scores[rows]))[:k]]
        return Hits(self._ids[rows].copy(), scores[rows].astype(float), n_eligible)
