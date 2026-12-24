"""Are F1's responsibilities honest inside the online loop? From raw telemetry, log and truth.

    uv run python reports/review/scripts/gate_honesty.py <online runs folder>

Only steps before the run is lost count: until the error first passes 30 m. "claimed" is the summed
responsibility of all candidates; "right" is the part on entries really within 3 m of the robot.
An honest rule has claimed = the number of steps where a match was right, so right / claimed near 1.
Steps are split by who held the majority: null ("doubtful") or a candidate ("sure"). Lap 1 is separate,
because there almost nothing in memory can be right.
"""
import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
print("condition        lap  steps kind      |  steps  claimed   right  right/claimed | heading var added per run, median and worst")
for c in ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30"):
    total, added = {}, {}
    lost = []
    for seed in range(1000, 1020):
        d = root / c / "mixture_null" / f"seed_{seed}"
        with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
            true, t = g["poses"][f["obs_index"]], f["t"][f["obs_index"]]
        s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
        err = np.hypot(*(np.array([x["estimate"][:2] for x in s]) - true[:, :2]).T)
        end = int(np.argmax(err > 30)) if (err > 30).any() else len(s)
        lost.append(t[end] if end < len(s) else np.inf)
        var = np.array([x["cov"][2][2] for x in s])
        for i in range(1, end):
            r = np.array(s[i]["responsibilities"])
            if not s[i]["accepted"] or not len(r):
                continue
            ids = np.array(s[i]["candidates"]["ids"])
            ok = np.hypot(*(true[ids, :2] - true[i, :2]).T) <= 3
            key = 1 if i < len(s) // 3 else 2, "sure" if r.max() > s[i]["null_weight"] else "doubtful"
            v = total.setdefault(key, np.zeros(3))
            v += 1, r.sum(), r[ok].sum()
            a = added.setdefault(key, {})
            a[seed] = a.get(seed, 0) + var[i] - var[i - 1]
    for key in sorted(total):
        n, claimed, right = total[key]
        a = list(added[key].values())
        print(f"{c:16s} {'1' if key[0] == 1 else '2-3':4s} {key[1]:15s} | {n:6.0f} {claimed:8.1f} {right:7.1f}   {right / claimed:6.2f}        | {np.median(a):+.3f} {np.max(a):+.2f}")
    k = np.isfinite(lost)
    print(f"{c}: {k.sum()} of 20 runs pass 30 m, {sum(np.array(lost) < 629)} of them on lap 1")
