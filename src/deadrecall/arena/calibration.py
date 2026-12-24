"""Fit the appearance model on the calibration seeds. This step uses ground truth on purpose.

Only the similarity samples reach a run, as a file, and the run refits the model from them.

* **same**: two looks at one physical place, neither of them novel. Novelty is left to the
  decoder's null hypothesis; counting it here as well would charge for it twice.
* **different**: true positions more than ``FAR`` metres apart. Look-alike places and novel looks
  stay in, because they are what retrieval really returns when it is wrong.
* Pairs in between (another place, but within ``FAR``) are left out of both.
* **Each observation is used at most once per class**, so the pairs of a run do not repeat each
  other. ``kde_ratio`` treats the number of pairs as the strength of its evidence, and all pairs of
  3,775 observations would claim millions of samples where there are a few thousand. Look-alike
  places still share a look, so the honest number is lower again.
* Both looks are more than ``exclude_recent_s`` apart in time, as they are for a real query.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from deadrecall.arena.oracle import make_run_world
from deadrecall.contracts import AppearanceModel, GroundTruth, SensorLog
from deadrecall.registry import build

FAR = 3.0


def pairs(
    log: SensorLog, truth: GroundTruth, exclude_recent_s: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Similarities of random, non-overlapping pairs: (same, different)."""
    t, xy = truth.t[log.obs_index], truth.poses[log.obs_index][:, :2]
    place, novel = np.asarray(truth.obs_place), np.asarray(truth.obs_novel, bool)
    a = np.asarray(log.appearance, float)

    def similarity(i, j):
        return np.clip(np.einsum("ij,ij->i", a[i], a[j]), -1, 1).astype(np.float32)

    used, chosen = np.zeros(len(t), bool), []
    for p in np.unique(place[place >= 0]):
        visits = np.flatnonzero((place == p) & ~novel)
        i, j = visits[np.stack(np.triu_indices(len(visits), k=1))]
        apart = np.flatnonzero(np.abs(t[i] - t[j]) > exclude_recent_s)
        for k in rng.permutation(apart).tolist():
            if not (used[i[k]] or used[j[k]]):
                used[i[k]] = used[j[k]] = True
                chosen.append((i[k], j[k]))
    same = similarity(*np.array(chosen, int).reshape(-1, 2).T)

    i, j = rng.permutation(len(t))[: len(t) // 2 * 2].reshape(2, -1)
    keep = (np.abs(t[i] - t[j]) > exclude_recent_s) & (np.hypot(*(xy[i] - xy[j]).T) > FAR)
    return same, similarity(i[keep], j[keep])


def calibrate(
    world: dict[str, Any], map_laps: int, seeds: list[int], exclude_recent_s: float, path: Path
) -> None:
    """Save the similarity samples for one world. The same world and seeds give the same file."""
    same, different = [], []
    for seed in seeds:
        log, truth, *_ = make_run_world(world, map_laps, seed)
        s, d = pairs(log, truth, exclude_recent_s, np.random.default_rng(seed))
        same.append(s)
        different.append(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part.npz")  # an interrupted step must not leave half a file
    np.savez_compressed(
        part, same=np.concatenate(same), different=np.concatenate(different), seeds=seeds
    )
    part.replace(path)


def fit(spec: dict[str, Any] | str, path: Path) -> AppearanceModel:
    with np.load(path) as f:
        return build("appearance", spec).fit(f["same"], f["different"])


def describe(path: Path) -> dict[str, Any]:
    """What a run records: how many pairs, from which seeds, and a hash of the samples.

    The hash is not of the file, because a zip file also holds timestamps.
    """
    h = hashlib.sha256()
    with np.load(path) as f:
        for key in ("same", "different", "seeds"):
            h.update(f[key].tobytes())
        return {
            "same_pairs": len(f["same"]),
            "different_pairs": len(f["different"]),
            "seeds": f["seeds"].tolist(),
            "digest": h.hexdigest()[:16],
        }
