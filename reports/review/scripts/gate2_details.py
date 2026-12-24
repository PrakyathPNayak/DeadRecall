"""Four details behind the second-gate report.

    uv run python reports/review/scripts/gate2_details.py <online runs folder> <online rows.jsonl>

1. Rule 1 with an exact interval: the 6th to 15th of 20 sorted differences (95.9% coverage, no resampling).
2. Seed 1109 at x10, every main and extra row.
3. The same seed at the start of lap 2, plain and new rule: error, and accepted steps by who held the majority.
4. x40: accepted updates led by a right or wrong place, lap 1 against laps 2-3, for each seed.
"""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
rows = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r
seeds = range(1100, 1120)


def load(c, m, seed):
    d = root / c / m / f"seed_{seed}"
    with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
        true, t = g["poses"][f["obs_index"], :2], f["t"][f["obs_index"]]
    s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
    return s, true, t, np.hypot(*(np.array([a["estimate"][:2] for a in s]) - true).T)


print("1. mixture minus dead reckoning, exact interval")
for c in ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30"):
    g = np.sort([rows[c, "mixture_null"][s]["rms"] - rows[c, "dead_reckoning"][s]["rms"] for s in seeds])
    print(f"   {c}: [{g[5]:+.2f}, {g[14]:+.2f}], {(g < 0).sum()} of 20 below zero")
print("2. x10, seed 1109: " + ", ".join(f"{m} {v[1109]['rms']:.1f} m {v[1109]['cover3']:.0%}" for (c, m), v in rows.items() if c == "alias10_novel10"))
print("3. x10, seed 1109, from 625 s: error m | accepted with null above, below one half, in the 5 s before")
for m in ("mixture_null_plain", "mixture_null"):
    s, true, t, err = load("alias10_novel10", m, 1109)
    out = []
    for a in np.arange(625, 666, 5):
        w = [x for x, ti in zip(s, t) if a - 5 < ti <= a and x["accepted"]]
        out.append(f"{a}: {err[np.searchsorted(t, a)]:.1f} | {sum(x['null_weight'] > .5 for x in w)}, {sum(x['null_weight'] <= .5 for x in w)}")
    print(f"   {m}: " + "; ".join(out))
print("4. x40 mixture_null, accepted updates led by a right/wrong place")
for low in (True, False):
    total = np.zeros(4, int)
    for seed in seeds:
        cover = rows["alias40_novel30", "mixture_null"][seed]["cover3"]
        if (cover < 0.85) != low:
            continue
        s, true, t, err = load("alias40_novel30", "mixture_null", seed)
        k = np.zeros(4, int)
        for i, x in enumerate(s):
            if x["accepted"]:
                j = x["candidates"]["ids"][int(np.argmax(x["responsibilities"]))]
                k[2 * (i >= len(s) // 3) + int(np.hypot(*(true[j] - true[i])) > 3)] += 1
        total += k
        print(f"   {seed} coverage {cover:4.0%}: lap 1 {k[0]:3d}/{k[1]:3d}, laps 2-3 {k[2]:3d}/{k[3]:3d}; error at the end of lap 1 {err[len(s) // 3]:5.1f} m, dead reckoning {load('alias40_novel30', 'dead_reckoning', seed)[3][len(s) // 3]:5.1f} m")
    print(f"   {'under' if low else 'over'} 85%, together: lap 1 {total[0]}/{total[1]}, laps 2-3 {total[2]}/{total[3]}")
