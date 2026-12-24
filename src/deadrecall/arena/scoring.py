"""Score runs from their files: telemetry on one side, truth on the other."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from deadrecall.arena import adapters, metrics, oracle
from deadrecall.telemetry import read_telemetry

RPE_DISTANCES = (10.0, 50.0, 100.0)
SKIP_STEPS = 10  # NEES of the first steps divides one near-zero number by another
RADIUS = 3.0


def failed_score(reason: str) -> dict[str, Any]:
    """The score of a run with no usable result. It stays in every trajectory statistic."""
    return {
        "ok": False,
        "error": reason,
        "ate": float("inf"),
        "ate_aligned": float("inf"),
        "final_drift": float("inf"),
        "rpe": {f"{d:g}": float("inf") for d in RPE_DISTANCES},
        "coverage3": 0.0,
        "coverage2": 0.0,
        "nees3": None,
        "nees2": None,
        "recall": None,
        "association": None,
        "accepted": None,
        "world_digest": None,
        "calibration": None,
        "seconds": None,
    }


def score_run(out_dir: str | Path) -> dict[str, Any]:
    """Never raises for a missing, killed, crashed or truncated run: those score as failures."""
    out = Path(out_dir)
    try:
        status = json.loads((out / "status.json").read_text())
    except (OSError, ValueError):
        return failed_score("no status file: the run never started or was lost")
    kept = {k: status.get(k) for k in ("world_digest", "calibration", "seconds")}
    if status.get("state") != "ok":
        reason = status.get("error") or f"left in state {status.get('state')!r}"
        return {**failed_score(reason), **kept}
    try:
        return {**_score(out, status), **kept}
    except Exception as e:
        return {**failed_score(f"cannot be scored: {type(e).__name__}: {e}"), **kept}


def _score(out: Path, status: dict[str, Any]) -> dict[str, Any]:
    config = status["config"]
    log, truth = adapters.load_log(out / "log.npz"), adapters.load_truth(out / "truth.npz")
    steps = read_telemetry(out / "telemetry.jsonl")
    if [s["i"] for s in steps] != list(range(len(log.obs_index))) or not steps:
        raise ValueError(f"{len(steps)} telemetry steps for {len(log.obs_index)} observations")
    est = np.array([s["estimate"] for s in steps], float)
    covs = np.array([s["cov"] for s in steps], float)
    true = truth.poses[log.obs_index]
    error = metrics.ate(est, true)
    if not np.isfinite(error):
        raise ValueError("the estimate is not finite")
    nees3, nees2 = (metrics.nees(est, covs, true, d)[SKIP_STEPS:] for d in (3, 2))
    score = {
        "ok": True,
        "error": None,
        "ate": error,
        "ate_aligned": metrics.ate(est, true, "se2"),
        "final_drift": metrics.final_drift(est, true),
        "rpe": {f"{d:g}": metrics.relative_error(est, true, d) for d in RPE_DISTANCES},
        "coverage3": metrics.coverage(nees3, 3),
        "coverage2": metrics.coverage(nees2, 2),
        "nees3": nees3,
        "nees2": nees2,
        "recall": None,
        "association": None,
        "accepted": None,
    }
    if config["memory"] is None:
        return score
    return {**score, **_retrieval(out, config, log, truth, steps, true)}


def _retrieval(out, config, log, truth, steps, true) -> dict[str, Any]:
    t = np.array([s["t"] for s in steps])
    novel = np.asarray(truth.obs_novel, bool)
    wrote = np.array([s["wrote"] for s in steps if s["wrote"] is not None], int)
    entries = {"ids": wrote, "xy": true[wrote, :2], "t": t[wrote], "novel": novel[wrote]}
    if config["mode"] == "prior_map":
        surveyed = oracle.load_map(out / "oracle_map.npz")
        n = len(surveyed.ids)
        extra = {
            "ids": surveyed.ids,
            "xy": surveyed.poses[:, :2],
            "t": np.full(n, oracle.MAP_WRITTEN_AT),
            "novel": np.zeros(n, bool),
        }
        entries = {k: np.concatenate([v, extra[k]]) for k, v in entries.items()}

    found = [np.array(s["candidates"]["ids"], int) for s in steps]
    recall = metrics.recall_counts(
        true[:, :2], t, novel, found, entries["ids"], entries["xy"], entries["t"],
        entries["novel"], config["loop"]["exclude_recent_s"], radius=RADIUS,
    )  # fmt: skip

    # Responsibilities have one row per candidate, and a merged place puts its total on its leader,
    # so the largest one names the entry whose true position is judged. A decoder that blends its
    # candidates (D1) reports none: it trusts no single entry, and the rate is not applicable.
    blended = any(s["candidates"]["ids"] and not s["responsibilities"] for s in steps)
    order = np.argsort(entries["ids"])
    ids, xy = entries["ids"][order], entries["xy"][order]
    chosen = []
    for s, candidates in zip(steps, found, strict=True):
        r = s["responsibilities"]
        trusted = s["accepted"] and r and max(r) > s["null_weight"]
        row = metrics.lookup(ids, candidates[[int(np.argmax(r))]])[0] if trusted else None
        chosen.append(None if row is None else xy[row])
    return {
        "recall": recall,
        "association": None
        if blended
        else metrics.false_association_counts(true[:, :2], chosen, RADIUS),
        "accepted": sum(s["accepted"] for s in steps) / len(steps),
    }
