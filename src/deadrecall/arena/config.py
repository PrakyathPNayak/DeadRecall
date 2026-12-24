"""Experiment files: a grid of conditions x methods x seeds, expanded into plain run configs."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

from deadrecall.arena.seeds import split_seeds

MODES = ("prior_map", "online")
REQUIRED = {"name", "mode", "seeds", "world", "proprio", "conditions", "methods", "baseline"}
SHARED = {
    "memory": {"name": "standard", "key": "K0", "index": "exact", "update": "M0"},
    "appearance": {"name": "kde_ratio"},
    "map_laps": 1,
    "loop": {},
    "timeout_s": 300,
    "imports": [],  # extra modules that register plug-ins (tests use this)
}
OPTIONAL = {*SHARED, "processes", "tuning", "notes"}
METHOD_KEYS = {"decoder", "fusion", "memory", "loop"}
LOOP = {"k": 10, "exclude_recent_s": 20.0, "submap_length_m": 10.0}


def load_experiment(path: str | Path) -> dict[str, Any]:
    return check_experiment(yaml.safe_load(Path(path).read_text()))


def check_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    """Fill in defaults and resolve a split name into seeds. A misspelt key is an error."""
    if missing := REQUIRED - set(exp):
        raise ValueError(f"experiment lacks {sorted(missing)}")
    if unknown := set(exp) - REQUIRED - OPTIONAL:
        raise ValueError(f"unknown experiment keys {sorted(unknown)}")
    if exp["mode"] not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    exp = {**copy.deepcopy(SHARED), **copy.deepcopy(exp)}
    if exp["mode"] == "prior_map" and exp["map_laps"] < 1:
        raise ValueError("prior_map needs at least one map lap")
    if isinstance(exp["seeds"], str):
        exp["seeds"] = split_seeds(exp["seeds"])
    if not exp["seeds"] or len(set(exp["seeds"])) != len(exp["seeds"]):
        raise ValueError("seeds must be distinct and not empty")
    if exp["baseline"] not in exp["methods"]:
        raise ValueError(f"baseline {exp['baseline']!r} is not one of the methods")
    for name in [exp["name"], *exp["conditions"], *exp["methods"]]:
        if not re.fullmatch(r"[\w.+-]+", name):
            raise ValueError(f"{name!r} cannot be used as a directory name")
    for name, method in exp["methods"].items():
        if unknown := set(method or {}) - METHOD_KEYS:
            raise ValueError(f"unknown keys {sorted(unknown)} in method {name!r}")
    run_config(exp, next(iter(exp["conditions"])), exp["baseline"])
    return exp


def run_config(exp: dict[str, Any], condition: str, method: str) -> dict[str, Any]:
    """Everything ``run_one`` needs, as plain data. An empty method is pure dead reckoning."""
    m = exp["methods"][method] or {}
    if ("decoder" in m) != ("fusion" in m):
        raise ValueError(f"method {method!r} needs both a decoder and a fusion rule, or neither")
    loop = {**LOOP, **exp["loop"], **m.get("loop", {})}
    if unknown := set(loop) - set(LOOP):
        raise ValueError(f"unknown loop settings {sorted(unknown)}")
    return copy.deepcopy(
        {
            "experiment": exp["name"],
            "condition": condition,
            "method": method,
            "mode": exp["mode"],
            "world": {**exp["world"], **exp["conditions"][condition]},
            "map_laps": exp["map_laps"],
            "proprio": exp["proprio"],
            "memory": m.get("memory", exp["memory"]) if m else None,
            "decoder": m.get("decoder"),
            "fusion": m.get("fusion"),
            "appearance": exp["appearance"],
            "loop": loop,
            "timeout_s": exp["timeout_s"],
            "imports": exp["imports"],
        }
    )


def grid(exp: dict[str, Any]) -> list[tuple[str, str, int]]:
    """Every run the experiment must account for, whether or not it left any files."""
    return [(c, m, int(s)) for c in exp["conditions"] for m in exp["methods"] for s in exp["seeds"]]


def run_dir(root: Path, condition: str, method: str, seed: int) -> Path:
    return Path(root) / condition / method / f"seed_{seed}"
