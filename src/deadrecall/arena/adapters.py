"""Every call from arena/ into world/ is made here, so a changed signature is a one-file fix."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from deadrecall.contracts import GroundTruth, ProprioModel, SensorLog
from deadrecall.registry import build


def make_world(spec: dict[str, Any], seed: int) -> tuple[SensorLog, GroundTruth]:
    return build("world", spec).generate(int(seed))


def make_proprio(spec: dict[str, Any] | str, log: SensorLog) -> ProprioModel:
    """The model may assume datasheet noise (``log.nominal``), never the true draw."""
    return build("proprio", spec, nominal=dict(log.nominal))


# io is imported when used: arena/ must import even where world/ is only a stub.


def save_log(path: Path, log: SensorLog) -> None:
    from deadrecall.world import io

    io.save_log(path, log)


def load_log(path: Path) -> SensorLog:
    from deadrecall.world import io

    return io.load_log(path)


def save_truth(path: Path, truth: GroundTruth) -> None:
    from deadrecall.world import io

    io.save_truth(path, truth)


def load_truth(path: Path) -> GroundTruth:
    from deadrecall.world import io

    return io.load_truth(path)
