"""Update policies: what happens to stored entries when EM moves their submaps.

A policy owns the submap poses, the entries, the index (or indexes) and the search. ``standard``
only validates, ranks and packs results. A new policy is a new module with an ``UpdatePolicy``
subclass on the ``update`` axis:

* M1 overrides ``apply_corrections``: new pose, then delete and re-add if ``key.uses_position``.
* M2 also returns new poses at once, but swaps in ``make_index()`` only now and then.
* M3 overrides ``add``, ``search`` and ``world_pose``, as below.

M3: moving the query into each submap frame
-------------------------------------------
Let submap s have world pose (R, t). Entries are stored once, as phi(x) of their position x in the
submap, and never touched again. The robot belief N(mu, S) is in the world. The kernel is isotropic,
so ``k(mu, R x + t) = k(R^T (mu - t), x)``. For each submap the query must therefore be encoded with

    mean  R^T (mu - t)      covariance  R^T S R

and the fade ``diag(W R^T S R W^T)`` differs per submap too, unless S is isotropic.

* A phase shift of one world query handles t but not R: ``phi_W(R^T y) = phi_{W R^T}(y)``. So each
  submap needs a fresh encoding (m phases, 2m trig calls), not only a shift. Shifts alone already
  gave one query per submap, so **rotation adds no searches; it changes how a query is made**.
  Ignoring R misplaces a point at radius r from the pivot by ``2 r sin(angle / 2)``: 1 m at 10 m
  and 0.1 rad.
* The match with a full re-encoding is up to kernel noise, not exact. Each heading uses different
  effective frequencies, so the noise differs between submaps, with the same size.
* Cost with S submaps, position-dependent key: S encodings. Exact search is then still one pass
  over N entries, each scored with its own submap's query. A graph index is searched with one query
  at a time, so it needs S searches and a merge of S * k hits. S grows with the path. At the Phase 1
  defaults (10 m submaps, one entry per 0.5 m) a submap holds about 20 entries, far too few for a
  graph to help.
* Keys with ``uses_position = False`` (K0, K4) need one global search, whatever S is. So does K3
  once the prior is so wide that the fade removes the position term.
* Searching only submaps near the prior cuts S to a few, but then a lost robot cannot recover
  unless one global appearance search is kept.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from deadrecall.contracts import Belief, MemoryEntry, UpdateStats, compose
from deadrecall.memory.exact import Hits, Index
from deadrecall.memory.keys import Key
from deadrecall.registry import register


class UpdatePolicy(ABC):
    """Default behaviour: one index of world-frame vectors, one search per query.

    ``standard`` guarantees that entries are valid, private copies with a new id and a known
    submap, and that submap poses are finite, wrapped copies.
    """

    def __init__(self, key: Key, make_index: Callable[[], Index]) -> None:
        self.key = key
        self.make_index = make_index
        self.index = make_index()
        self.submap_poses: dict[int, np.ndarray] = {}
        self.entries: dict[int, MemoryEntry] = {}
        self._world: dict[int, np.ndarray] = {}

    def add(self, entry: MemoryEntry) -> None:
        pose = compose(self.submap_poses[entry.submap_id], entry.pose_in_submap)
        self.index.add(entry.id, self.key.encode_entry(entry, pose), entry.written_at)
        self.entries[entry.id] = entry
        self._world[entry.id] = pose

    def search(self, appearance: np.ndarray, prior: Belief, n: int, exclude_after: float) -> Hits:
        return self.index.search(self.key.encode_query(appearance, prior), n, exclude_after)

    def world_pose(self, id: int) -> np.ndarray:
        """Current world pose of an entry under this policy."""
        return self._world[id]

    def world_cov(self, id: int) -> np.ndarray:
        """World-frame covariance. A policy that rotates submaps must rotate this as well."""
        return self.entries[id].cov

    @abstractmethod
    def apply_corrections(self, submap_poses: dict[int, np.ndarray]) -> UpdateStats: ...


@register("update", "M0")
class NeverCorrected(UpdatePolicy):
    """Entries stay where they were written. New submap poses apply to later writes only."""

    def apply_corrections(self, submap_poses: dict[int, np.ndarray]) -> UpdateStats:
        self.submap_poses.update(submap_poses)
        return UpdateStats(n_submaps=len(submap_poses))
