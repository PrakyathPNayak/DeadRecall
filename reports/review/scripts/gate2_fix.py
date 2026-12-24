"""Did the F1 change help on the second gate's seeds? New rule minus plain rule, paired by seed.

    uv run python reports/review/scripts/gate2_fix.py <online rows.jsonl>
"""
import json
import sys
import numpy as np

rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r["rms"]
draw = np.random.default_rng(2).integers(0, 20, (20000, 20))
for c in sorted({k[0] for k in rows}):
    g = np.array([rows[c, "mixture_null"][s] - rows[c, "mixture_null_plain"][s] for s in range(1100, 1120)])
    lo, hi = np.percentile(np.median(g[draw], axis=1), [2.5, 97.5])
    print(f"{c}: median {np.median(g):+.2f} [{lo:+.2f}, {hi:+.2f}] m; better on {(g < -0.01).sum()}, worse on {(g > 0.01).sum()} of 20 seeds; largest loss {g.max():+.1f} m")
