"""Two summaries of F2's NEES (divided by 3), and the share of dead reckoning's median error removed.

    uv run python reports/review/scripts/gate3_nees.py <online runs folder> <online rows.jsonl>
"""
import json
import sys
from pathlib import Path
import numpy as np

rows = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r["rms"]
draw = np.random.default_rng(4).integers(0, 20, (20000, 20))
for c in ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30"):
    out = []
    for seed in range(1200, 1220):
        d = Path(sys.argv[1]) / c / "hypotheses" / f"seed_{seed}"
        with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
            true = g["poses"][f["obs_index"]]
        s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
        e = np.array([a["estimate"] for a in s]) - true
        e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
        out.append(np.einsum("ni,ni->n", e, np.linalg.solve(np.array([a["cov"] for a in s]), e[..., None])[..., 0])[10:] / 3)
    step = np.mean(out, axis=0)
    a, b = (np.array([rows[c, m][s] for s in range(1200, 1220)]) for m in ("hypotheses", "dead_reckoning"))
    boot = np.percentile(1 - np.median(a[draw], 1) / np.median(b[draw], 1), [2.5, 97.5])
    print(f"{c}: NEES averaged over seeds at each step: median step {np.median(step):.2f}, mean step {step.mean():.2f} | median error removed {1 - np.median(a) / np.median(b):.0%} [{boot[0]:.0%}, {boot[1]:.0%}]")
