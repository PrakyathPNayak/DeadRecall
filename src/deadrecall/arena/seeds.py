"""Which seeds may be run. Held-out seeds need an explicit reason, and every use is logged."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[3]
SPLITS = ROOT / "configs" / "splits.yaml"
HELDOUT_LOG = ROOT / "experiments" / "heldout_log.jsonl"


class SplitError(RuntimeError):
    """These seeds may not be used for this purpose."""


def split_seeds(name: str, path: Path | None = None) -> list[int]:
    entry = yaml.safe_load((path or SPLITS).read_text())["simulation"][name]
    if isinstance(entry, dict):
        return list(range(entry["start"], entry["start"] + entry["count"]))
    return [int(s) for s in entry]


def authorize(
    seeds: list[int],
    heldout_reason: str | None = None,
    context: dict[str, Any] | None = None,
    splits: Path | None = None,
    log: Path | None = None,
) -> None:
    """Raise unless every seed may be *evaluated*. Calibration seeds never may: they were fitted."""
    fitted = sorted(set(seeds) & set(split_seeds("calibration", splits)))
    if fitted:
        raise SplitError(f"seeds {fitted} are calibration seeds and cannot be evaluated")
    held = sorted(set(seeds) & set(split_seeds("heldout", splits)))
    if not held:
        return
    if not (heldout_reason or "").strip():
        raise SplitError(f"seeds {held} are held out; give an explicit reason to use them")
    record = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "reason": heldout_reason,
        "seeds": held,
        **(context or {}),
    }
    path = log or HELDOUT_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")
