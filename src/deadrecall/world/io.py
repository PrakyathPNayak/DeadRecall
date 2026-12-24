"""Sensor logs and ground truth on disk: two files, plain NumPy ``.npz``, never pickled.

Each file states what it is, and the loaders refuse the other kind, so passing a truth file where a
log is expected fails instead of leaking. Only the fields of the dataclass are written. The path is
used exactly as given. ``GroundTruth.events`` must be JSON-serialisable.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from deadrecall.contracts import GroundTruth, SensorLog

_LOG_ARRAYS = ("t", "v", "omega", "obs_index", "appearance")
_TRUTH_ARRAYS = ("t", "poses", "obs_place", "obs_look", "obs_novel")
_EXTRA = "extra."


def _save(path: str | Path, meta: dict, arrays: dict[str, np.ndarray]) -> None:
    for name, a in arrays.items():
        if np.asarray(a).dtype.hasobject:
            raise TypeError(f"{name} is an object array, which would need pickle")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(meta)
    with path.open("wb") as f:
        np.savez(f, meta=np.array(text), **arrays)


def _load(path: str | Path, kind: str) -> tuple[dict, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        if meta["kind"] != kind:
            raise ValueError(f"{path} holds a {meta['kind']}, not a {kind}")
        return meta, {k: z[k] for k in z.files if k != "meta"}


def save_log(path: str | Path, log: SensorLog) -> None:
    meta = {"kind": "sensor_log", "name": log.name, "dt": log.dt, "nominal": log.nominal}
    arrays = {k: getattr(log, k) for k in _LOG_ARRAYS}
    _save(path, meta, arrays | {_EXTRA + k: v for k, v in log.extra.items()})


def load_log(path: str | Path) -> SensorLog:
    meta, arrays = _load(path, "sensor_log")
    extra = {k.removeprefix(_EXTRA): a for k, a in arrays.items() if k.startswith(_EXTRA)}
    return SensorLog(
        name=meta["name"], dt=meta["dt"], nominal=meta["nominal"], extra=extra,
        **{k: arrays[k] for k in _LOG_ARRAYS},
    )


def save_truth(path: str | Path, truth: GroundTruth) -> None:
    meta = {"kind": "ground_truth", "name": truth.name, "events": truth.events}
    _save(path, meta, {k: getattr(truth, k) for k in _TRUTH_ARRAYS})


def load_truth(path: str | Path) -> GroundTruth:
    meta, arrays = _load(path, "ground_truth")
    return GroundTruth(name=meta["name"], events=meta["events"], **arrays)
