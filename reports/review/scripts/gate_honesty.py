"""Is F1's null honest inside the online loop, and which updates inflate the heading? From raw files.

    uv run python reports/review/scripts/gate_honesty.py <online runs folder>

For every step with candidates, F1 claims "one of these is right" with probability 1 - null. Steps are
binned by that claim and compared with how often it is true, over the bin's steps:
  usable     a candidate that kept some responsibility is really within 3 m of the robot
  retrieved  any candidate is, including those the gate threw out
Honest means claimed = usable. Only steps before the error first passes the cutoff count, since after
that a wrong estimate, not a wrong rule, may be to blame. Steps are correlated: read these as sizes.
"""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
EDGES = [0, 0.05, 0.2, 0.5, 0.8, 0.95, 1.0001]
for c in ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30"):
    rows, passes, added = [], {10: 0, 30: 0}, {"null leads": [], "a match leads": []}
    for seed in range(1000, 1020):
        d = root / c / "mixture_null" / f"seed_{seed}"
        with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
            true = g["poses"][f["obs_index"]]
        s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
        err = np.hypot(*(np.array([x["estimate"][:2] for x in s]) - true[:, :2]).T)
        first = {k: int(np.argmax(err > k)) if (err > k).any() else len(s) for k in passes}
        for k in passes:
            passes[k] += first[k] < len(s)
        grew = {k: 0.0 for k in added}
        for i in range(1, first[30]):
            ids = np.array((s[i]["candidates"] or {"ids": []})["ids"], int)
            if not len(ids):
                continue
            q = np.array(s[i]["responsibilities"] or np.zeros(len(ids)))
            ok = np.hypot(*(true[ids, :2] - true[i, :2]).T) <= 3
            rows.append((1 if i < len(s) // 3 else 2, i < first[10], 1 - s[i]["null_weight"], (ok & (q > 0)).any(), ok.any()))
            if s[i]["accepted"]:
                grew["null leads" if s[i]["null_weight"] > 0.5 else "a match leads"] += s[i]["cov"][2][2] - s[i - 1]["cov"][2][2]
        for k, v in grew.items():
            added[k].append(v)
    a = np.array(rows, float)
    print(f"\n{c}: {passes[10]} of 20 runs pass 10 m, {passes[30]} pass 30 m")
    for k, v in added.items():
        print(f"  heading variance gained on accepted steps where {k}, before 30 m: median {np.median(v):+.3f}, worst {np.max(v):+.2f} rad^2")
    for cut in (30, 10):
        for lap in (1, 2):
            b = a[(a[:, 0] == lap) & ((cut == 30) | (a[:, 1] == 1))]
            print(f"  before {cut} m, lap {'1' if lap == 1 else '2-3'}:  steps {len(b)}, claimed {b[:, 2].sum():.1f}, usable {b[:, 3].sum():.0f}, retrieved {b[:, 4].sum():.0f}")
            for lo, hi in zip(EDGES, EDGES[1:]):
                x = b[(b[:, 2] >= lo) & (b[:, 2] < hi)]
                if len(x):
                    print(f"    claim {lo:4.2f}-{min(hi, 1):4.2f}: {len(x):6d} steps, claimed {x[:, 2].mean():6.3f}  usable {x[:, 3].mean():6.3f}  retrieved {x[:, 4].mean():6.3f}")
