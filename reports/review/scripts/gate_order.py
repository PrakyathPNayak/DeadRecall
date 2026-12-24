"""Pilot A's ordering, one paired step at a time, from my own scores.

    uv run python reports/review/scripts/gate_order.py <my rows.jsonl>

Each step says "a beats b": median of the paired difference a - b over 20 seeds with a bootstrap 95%
interval, and the number of seeds that agree. Pilot A's medians are from PROJECT.md 2.1.
"""
import json
import sys
import numpy as np

PILOT = {"alias01_novel00": (10.3, 1.2, 1.2, 3.3, 1.2), "alias04_novel10": (10.6, 59.6, 30.0, 7.0, 1.4),
         "alias10_novel10": (9.8, 70.8, 37.5, 5.4, 1.2), "alias40_novel30": (10.8, 74.8, 61.6, 8.3, 1.7)}
NAMES = ["dead_reckoning", "mean", "top1", "top1_gated", "mixture_null"]
rows = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r["rms"]
draw = np.random.default_rng(0).integers(0, 20, (10000, 20))
for c, pilot in PILOT.items():
    order = sorted(range(5), key=lambda i: pilot[i])
    x = [np.array([rows[c, m][s] for s in range(1000, 1020)]) for m in NAMES]
    med = [np.median(v) for v in x]
    print(f"{c}\n  pilot: " + " < ".join(f"{NAMES[i]} {pilot[i]}" for i in order))
    print("  here:  " + " < ".join(f"{NAMES[i]} {med[i]:.2f}" for i in np.argsort(med)))
    pairs = [(a, b) for i, a in enumerate(order) for b in order[i + 1:] if pilot[a] < pilot[b]]
    for a, b in pairs:
        g = x[a] - x[b]
        lo, hi = np.percentile(np.median(g[draw], axis=1), [2.5, 97.5])
        verdict = "holds" if hi < 0 else "REVERSED" if lo > 0 else "unclear"
        print(f"    {NAMES[a]:14s} beats {NAMES[b]:14s} {verdict:9s} {np.median(g):+7.2f} [{lo:+7.2f}, {hi:+7.2f}]  {int((g < 0).sum()):2d}/20 seeds")
