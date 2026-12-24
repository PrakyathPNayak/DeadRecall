"""Keys: what is stored in the index, what is searched for, and an optional re-ranking.

A new key is a new module with a ``Key`` subclass registered on the ``key`` axis. How K1-K4 fit:

* K1, K2, K3: ``encode_entry`` returns ``[a * appearance, b * phi(pose[:2])]``; ``encode_query``
  does the same from the prior (K3 with ``encoding.encode_uncertain``).
* K4: K0's vectors, ``n_fetch`` returns 50, and ``rescore`` adds a position term.

Frames. ``pose`` and ``prior`` are always in the *same* frame, but the update policy chooses which:
the world for M0-M2, the submap for M3. A key must not assume the world frame.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from deadrecall.contracts import Belief, Candidates, MemoryEntry
from deadrecall.registry import register


class Key(ABC):
    #: Whether stored vectors depend on the pose. If not, moving an entry needs no re-indexing.
    uses_position: bool = True

    @abstractmethod
    def encode_entry(self, entry: MemoryEntry, pose: np.ndarray) -> np.ndarray:
        """Vector to store. Use ``pose``, not ``entry.pose_in_submap``, for the position."""

    @abstractmethod
    def encode_query(self, appearance: np.ndarray, prior: Belief) -> np.ndarray: ...

    def n_fetch(self, k: int) -> int:
        """How many entries to take from the index when the caller wants ``k``."""
        return k

    def rescore(
        self, candidates: Candidates, appearance: np.ndarray, prior: Belief
    ) -> np.ndarray | None:
        """New ranking scores for the fetched entries (world frame), or None to keep the order."""
        return None


@register("key", "K0")
class AppearanceKey(Key):
    """Appearance only: the score is the cosine similarity and the prior is ignored."""

    uses_position = False

    def encode_entry(self, entry: MemoryEntry, pose: np.ndarray) -> np.ndarray:
        return entry.appearance

    def encode_query(self, appearance: np.ndarray, prior: Belief) -> np.ndarray:
        return appearance
