"""Published second-gate tables against my own scores.

    uv run python reports/review/scripts/gate2_compare.py <run folder>/report.md <my rows.jsonl>

Values must match after rounding. Interval ends come from two different bootstraps, so for them only the
largest disagreement is printed.
"""
import json
import re
import sys
import numpy as np

rows = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r
seeds = range(1100, 1120)
count, wrong, seen, ends = {}, [], set(), 0.0


def check(what, key, published, mine, digits=0):
    count[what] = count.get(what, 0) + 1
    if abs(float(published) - mine) > 0.5 * 10**-digits + 1e-9:
        wrong.append((what, *key, published, round(float(mine), digits + 2)))


for line in open(sys.argv[1]):
    if not line.startswith("| alias"):
        continue
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    key = c[0], c[1].replace("*(extra)*", "").strip()
    runs = [rows[key][s] for s in seeds]
    x = np.array([r["rms"] for r in runs])
    g = x - np.array([rows[key[0], "dead_reckoning"][s]["rms"] for s in seeds])
    if len(c) == 11:
        seen.add(key)
        check("median", key, c[2].split()[0], np.median(x), 1)
        check("p95 as the 19th of 20", key, c[3], np.sort(x)[18], 1)
        check("worst", key, c[4].split()[0], x.max(), 1)
        check("worst seed", key, re.search(r"\((\d+)\)", c[4])[1], 1100 + int(x.argmax()))
        check("failures", key, c[5].split("/")[0], int((g > 0).sum()))
        check("final drift", key, c[9], np.median([r["final"] for r in runs]), 1)
        if c[7] != "-":
            mid, lo, hi = map(float, re.findall(r"-?\d+\.\d+", c[7]))
            check("paired difference", key, mid, np.median(g), 1)
            boot = np.median(g[np.random.default_rng(1).integers(0, 20, (20000, 20))], axis=1)
            ends = max(ends, *np.abs(np.percentile(boot, [2.5, 97.5]) - [lo, hi]))
    else:
        mean, worst = (v.strip(" %") for v in c[2].split("/"))
        cover = [r["cover3"] for r in runs]
        check("coverage, mean", key, mean, 100 * np.mean(cover))
        check("coverage, worst seed", key, worst, 100 * min(cover))
        if " of " in c[7]:
            share, n = c[7].split("% of ")
            total = sum(r["trusted"] for r in runs)
            check("trusted matches", key, n, total)
            check("false associations", key, share, 100 * sum(r["false"] for r in runs) / total)
        if c[8] != "n/a":
            check("accepted, median", key, c[8].strip("%"), 100 * np.median([r["accepted"] for r in runs]))
print(f"{len(seen)} of {len(rows)} cells found. Checked: {count}")
print(f"largest difference between interval ends: {ends:.2f} m")
print(f"mismatches beyond rounding: {len(wrong)}", *("\n   " + " ".join(map(str, w)) for w in wrong))
