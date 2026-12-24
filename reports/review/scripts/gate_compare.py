"""Published gate tables against my own scores, cell by cell.

    uv run python reports/review/scripts/gate_compare.py <gate log> <my rows.jsonl>

A cell mismatches if the published value is not mine after rounding to the published digits.
"""
import json
import re
import sys
import numpy as np

rows = {}
for line in open(sys.argv[2]):
    r = json.loads(line)
    rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r
lines = [[c.strip() for c in x.strip().strip("|").split("|")] for x in open(sys.argv[1]) if x.startswith("| alias")]
checked, wrong, seen = {}, [], set()


def check(what, key, published, mine, digits):
    checked[what] = checked.get(what, 0) + 1
    if abs(float(published) - mine) > 0.5 * 10**-digits + 1e-9:
        wrong.append((what, *key, published, round(mine, digits + 2)))


for c in lines:
    key = c[0], c[1].replace("*(extra)*", "").strip()
    runs = [rows[key][s] for s in range(1000, 1020)]
    base = [rows[key[0], "dead_reckoning"][s]["rms"] for s in range(1000, 1020)]
    x = np.array([r["rms"] for r in runs])
    if len(c) == 11:  # the trajectory table
        seen.add(key)
        check("median", key, c[2].split()[0], np.median(x), 1)
        check("p95 as the 19th of 20", key, c[3], np.sort(x)[18], 1)
        check("worst", key, c[4].split()[0], x.max(), 1)
        check("worst seed", key, re.search(r"\((\d+)\)", c[4])[1], 1000 + int(x.argmax()), 0)
        check("failures of 20", key, c[5].split("/")[0], int((x > base).sum()), 0)
        if c[7] != "-":
            check("paired difference", key, c[7].split()[0], np.median(x - base), 1)
        check("final drift", key, c[9], np.median([r["final"] for r in runs]), 1)
    elif len(c) == 10 and "/" in c[2]:  # calibration
        a, b = (float(v.strip(" %")) for v in c[2].split("/"))
        check("pose coverage", key, a, 100 * np.median([r["cover3"] for r in runs]), 0)
        check("position coverage", key, b, 100 * np.median([r["cover2"] for r in runs]), 0)
        if " of " in c[7]:
            f, n = c[7].split("% of ")
            total = sum(r["trusted"] for r in runs)
            check("trusted matches", key, n, total, 0)
            check("false associations", key, f, 100 * sum(r["false"] for r in runs) / total, 0)
        if c[8] != "n/a":
            check("accepted, median over seeds", key, c[8].strip("%"), 100 * np.median([r["accepted"] for r in runs]), 0)
print(f"{len(seen)} of {len(rows)} condition x method cells found. Checked: {checked}")
print(f"mismatches beyond rounding: {len(wrong)}")
for w in wrong:
    print("  ", *w)
