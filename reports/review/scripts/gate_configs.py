"""Every run's own status.json against the settings sheet in PHASE1.md, and its world against a fresh one.

    uv run python reports/review/scripts/gate_configs.py <my rows.jsonl> <runs folder>
"""
import json
import sys
from pathlib import Path
import numpy as np
from deadrecall.registry import build

rows = [json.loads(x) for x in open(sys.argv[1])]
mode = rows[0]["config"]["mode"]
cor, prior, other = ("none", "entry", "occupancy") if mode == "prior_map" else ("ci", "occupancy", "entry")
d3 = lambda p: {"name": "D3", "place_prior": p, "area": 10000}  # noqa: E731
f1 = lambda c: {"name": "F1", "gate": 0.99, "correlation": c, "area": 10000}  # noqa: E731
f0 = lambda g, c: {"name": "F0", "gate": g, "correlation": c}  # noqa: E731
want = {
    "dead_reckoning": (None, None), "mean": ({"name": "D1", "include_spread": False}, f0(1.0, cor)),
    "top1": ({"name": "D0"}, f0(1.0, cor)), "top1_gated": ({"name": "D0"}, f0(0.99, cor)),
    "mixture_null": (d3(prior), f1(cor)), "mean_spread": ({"name": "D1", "include_spread": True}, f0(1.0, cor)),
    f"mixture_null_{other}": (d3(other), f1(cor)), "mixture_null_k50": (d3(prior), f1(cor)),
    "mixture_null_uncorrected": (d3(prior), f1("none")), "top1_gated_uncorrected": ({"name": "D0"}, f0(0.99, "none"))}
worlds = {"alias01_novel00": (1, 0.0), "alias04_novel10": (4, 0.1), "alias10_novel10": (10, 0.1), "alias40_novel30": (40, 0.3)}
bad = 0
for r in rows:
    c = r["config"]
    a, n = worlds[r["condition"]]
    ok = (c["decoder"], c["fusion"]) == want[r["method"]] and c["loop"]["k"] == (50 if r["method"].endswith("k50") else 10)
    ok &= c["world"] == {"name": "fig8", "laps": 3, "alias": a, "novel": n} and c["loop"]["exclude_recent_s"] == 20 and c["loop"]["submap_length_m"] == 10
    ok &= c["memory"] is None if r["method"] == "dead_reckoning" else c["memory"] == {"name": "standard", "key": "K0", "index": "exact", "update": "M0"}
    bad += not ok
print(f"{mode}: {len(rows)} runs, {bad} differ from the settings sheet; methods {sorted({r['method'] for r in rows})}")
worst = 0.0
for c, (a, n) in worlds.items():
    for seed in (1000, 1007, 1014, 1019):
        log, truth = build("world", {"name": "fig8", "laps": 4, "alias": a, "novel": n}).generate(seed)
        d = Path(sys.argv[2]) / c / "mixture_null" / f"seed_{seed}"
        with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
            m, k = len(f["obs_index"]), len(f["t"])
            worst = max(worst, np.abs(f["v"] - log.v[:k]).max(), np.abs(f["omega"] - log.omega[:k]).max(),
                        np.abs(f["appearance"] - log.appearance[:m]).max(), np.abs(g["poses"] - truth.poses[:k]).max())
print(f"  16 worlds generated again: largest difference in odometry, descriptors or truth {worst}")
