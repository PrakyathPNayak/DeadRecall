"""One JSON line per estimator step. Holds no ground truth, by construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED = ("t", "estimate", "cov", "candidates", "responsibilities", "null_weight", "update_cost")


def _plain(o: Any):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"cannot serialise {type(o)}")


class TelemetryWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w")

    def step(self, **record: Any) -> None:
        missing = [k for k in REQUIRED if k not in record]
        if missing:
            raise ValueError(f"telemetry step is missing {missing}")
        self._file.write(json.dumps(record, default=_plain, allow_nan=False) + "\n")

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> TelemetryWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_telemetry(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f]
