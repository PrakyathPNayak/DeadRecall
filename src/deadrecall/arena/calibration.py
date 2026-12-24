"""Fit the appearance model on the calibration seeds. This step uses ground truth on purpose.

Only the similarity samples reach a run, as a file, and the run refits the model from them.

* **same**: two looks at one physical place, neither of them novel. Novelty is left to the
  decoder's null hypothesis; counting it here as well would charge for it twice.
* **different**: true positions more than ``FAR`` metres apart. Look-alike places and novel looks
  stay in, because they are what retrieval really returns when it is wrong.
* Pairs in between (another place, but within ``FAR``) are left out of both.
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
MAX_SAME, MAX_DIFFERENT = 5_000, 50_000  # per seed


def pairs(
    log: SensorLog, truth: GroundTruth, exclude_recent_s: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random samples of (same, different) similarities, without building all pairs at once."""
    t, xy = truth.t[log.obs_index], truth.poses[log.obs_index][:, :2]
    place, novel = np.asarray(truth.obs_place), np.asarray(truth.obs_novel, bool)
    a = np.asarray(log.appearance, float)

    def similarity(i, j, keep, limit):
        keep = np.flatnonzero(keep & (np.abs(t[i] - t[j]) > exclude_recent_s))
        if len(keep) > limit:
            keep = rng.choice(keep, limit, replace=False)
        return np.clip(np.einsum("ij,ij->i", a[i[keep]], a[j[keep]]), -1, 1).astype(np.float32)

    groups = [np.flatnonzero((place == p) & ~novel) for p in np.unique(place[place >= 0])]
    rows = [g[np.stack(np.triu_indices(len(g), k=1))] for g in groups]
    i, j = np.concatenate(rows, axis=1) if rows else np.zeros((2, 0), int)
    same = similarity(i, j, np.ones(len(i), bool), MAX_SAME)

    i, j = rng.integers(0, len(t), (2, 4 * MAX_DIFFERENT))
    return same, similarity(i, j, np.hypot(*(xy[i] - xy[j]).T) > FAR, MAX_DIFFERENT)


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
    np.savez_compressed(
        path, same=np.concatenate(same), different=np.concatenate(different), seeds=seeds
    )


def fit(spec: dict[str, Any] | str, path: Path) -> AppearanceModel:
    with np.load(path) as f:
        return build("appearance", spec).fit(f["same"], f["different"])


def digest(path: Path) -> str:
    """Hash of the samples themselves; a zip file also holds timestamps."""
    h = hashlib.sha256()
    with np.load(path) as f:
        for key in ("same", "different", "seeds"):
            h.update(f[key].tobytes())
    return h.hexdigest()[:16]
