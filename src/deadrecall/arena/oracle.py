"""The steps that prepare a run using ground truth. Nothing here is called by the estimator loop.

A world is generated once with ``map_laps`` extra laps and cut in two:

* the **run**: the first ``laps`` laps. Its log is all that the estimator ever receives, and scores
  cover these laps only.
* the **map laps**: in ``prior_map`` mode they fill the memory with true positions. Their
  descriptors have fresh noise, so a query cannot find its own descriptor. In ``online`` mode they
  are thrown away, so both modes see identical runs.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from deadrecall.arena.adapters import make_world
from deadrecall.contracts import GroundTruth, Memory, MemoryEntry, SensorLog

# Far from any id that the estimator hands out for its own entries and submaps.
FIRST_MAP_ID = 10_000_000
MAP_SUBMAP = 1_000_000
MAP_WRITTEN_AT = -1e6  # long before the run, so ``exclude_after`` never removes a map entry
MAP_SIGMA = 0.01  # metres and radians; a surveyed map, but the covariance stays invertible
COVER_RADIUS = 3.0
MIN_COVER = 0.95


@dataclass(frozen=True)
class OracleMap:
    ids: np.ndarray  # (E,)
    appearance: np.ndarray  # (E, A)
    poses: np.ndarray  # (E, 3) true poses


def make_run_world(world: dict[str, Any], map_laps: int, seed: int):
    """(run log, run truth, map log, map truth). The last two are ``None`` without map laps."""
    if not map_laps:
        return *make_world(world, seed), None, None
    laps = world["laps"]
    log, truth = make_world({**world, "laps": laps + map_laps}, seed)
    # Speed is the same on every lap, so laps have equal shares of the samples.
    n = round(len(log.t) * laps / (laps + map_laps))
    return *cut(log, truth, 0, n), *cut(log, truth, n, len(log.t))


def cut(log: SensorLog, truth: GroundTruth, start: int, stop: int) -> tuple[SensorLog, GroundTruth]:
    """Samples ``start:stop`` and the observations made in them. Times are not shifted."""
    n, m = len(log.t), len(log.obs_index)
    rows = np.flatnonzero((log.obs_index >= start) & (log.obs_index < stop))

    def part(value):
        if not isinstance(value, np.ndarray) or value.ndim == 0:
            return value
        if n == m and len(value) == n:
            raise ValueError("cannot tell samples from observations: as many of each")
        return value[start:stop] if len(value) == n else value[rows] if len(value) == m else value

    return (
        replace(
            log,
            t=log.t[start:stop],
            v=log.v[start:stop],
            omega=log.omega[start:stop],
            obs_index=log.obs_index[rows] - start,
            appearance=log.appearance[rows],
            extra={k: part(v) for k, v in log.extra.items()},
        ),
        replace(
            truth,
            t=truth.t[start:stop],
            poses=truth.poses[start:stop],
            obs_place=truth.obs_place[rows],
            obs_look=truth.obs_look[rows],
            obs_novel=truth.obs_novel[rows],
        ),
    )


def survey(
    run_log: SensorLog, run_truth: GroundTruth, log: SensorLog, truth: GroundTruth
) -> OracleMap:
    """Map entries at true poses, without novel looks. Fails if the map misses the run's route."""
    keep = np.flatnonzero(~truth.obs_novel)
    poses = truth.poses[log.obs_index[keep]]
    # Novel looks leave holes in the map, so cover is judged on where observations were made.
    seen = cKDTree(truth.poses[log.obs_index][:, :2])
    gap, _ = seen.query(run_truth.poses[run_log.obs_index][:, :2])
    if np.mean(gap <= COVER_RADIUS) < MIN_COVER:
        raise RuntimeError(
            f"map laps pass within {COVER_RADIUS} m of only {np.mean(gap <= COVER_RADIUS):.0%} of "
            "the run: do extra laps repeat the route?"
        )
    return OracleMap(FIRST_MAP_ID + keep, np.array(log.appearance[keep]), np.array(poses))


def fill(memory: Memory, oracle: OracleMap) -> dict[int, np.ndarray]:
    """Write the surveyed map into an empty memory. Returns the submap poses it created."""
    submaps = {MAP_SUBMAP: np.zeros(3)}
    memory.apply_corrections(submaps)
    for id, appearance, pose in zip(oracle.ids, oracle.appearance, oracle.poses, strict=True):
        memory.write(
            MemoryEntry(
                id=int(id),
                appearance=appearance,
                submap_id=MAP_SUBMAP,
                pose_in_submap=pose,
                cov=np.eye(3) * MAP_SIGMA**2,
                written_at=MAP_WRITTEN_AT,
                evidence={"source": "oracle"},
            )
        )
    return submaps


def save_map(path: Path, oracle: OracleMap) -> None:
    np.savez(path, ids=oracle.ids, appearance=oracle.appearance, poses=oracle.poses)


def load_map(path: Path) -> OracleMap:
    with np.load(path) as f:
        return OracleMap(f["ids"], f["appearance"], f["poses"])
