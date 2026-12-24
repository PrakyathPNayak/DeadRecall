"""The third gate's rules, from my own rows (gate_rescore.py read), and the published tables.

    uv run python reports/review/scripts/gate3_rules.py <online rows.jsonl> <prior map rows.jsonl> <online report.md> <prior map report.md>

Intervals of paired differences: 6th to 15th of 20 sorted values, as the rules say. The bootstrap verdict is
printed too, to show whether the change of method decided anything.
"""
import json
import re
import sys
import numpy as np

CONDITIONS = {"alias01_novel00": (1, 0.0), "alias04_novel10": (4, 0.1), "alias10_novel10": (10, 0.1), "alias40_novel30": (40, 0.3)}
SEEDS = list(range(1200, 1220))
F2 = {"name": "F2", "gate": 0.99, "area": 10000, "look_length": 3.0, "merge_sigma": 0.5, "prune": 0.0001, "max_branches": 30}


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r
    assert all(sorted(v) == SEEDS for v in rows.values())
    return rows


def settings(rows, mode):
    cor, prior = ("ci", "occupancy") if mode == "online" else ("none", "entry")
    f0 = lambda g: {"name": "F0", "gate": g, "correlation": cor}  # noqa: E731
    d3 = {"name": "D3", "place_prior": prior, "area": 10000}
    want = {"dead_reckoning": (None, None), "mean": ({"name": "D1", "include_spread": False}, f0(1.0)), "top1": ({"name": "D0"}, f0(1.0)),
            "top1_gated": ({"name": "D0"}, f0(0.99)), "hypotheses": (d3, F2 | {"correlation": cor}),
            "mixture_null": (d3, {"name": "F1", "max_null": 0.5, "gate": 0.99, "correlation": cor, "area": 10000})}
    bad = 0
    for (c, m), v in rows.items():
        a, n = CONDITIONS[c]
        for r in v.values():
            q = r["config"]
            bad += not ((q["decoder"], q["fusion"]) == want[m] and q["mode"] == mode and q["map_laps"] == 1
                        and q["world"] == {"name": "fig8", "laps": 3, "alias": a, "novel": n}
                        and q["loop"] == {"k": 10, "exclude_recent_s": 20, "submap_length_m": 10}
                        and q["memory"] == (None if m == "dead_reckoning" else {"name": "standard", "key": "K0", "index": "exact", "update": "M0"}))
    print(f"{mode}: {sum(map(len, rows.values()))} runs in {len(rows)} cells, {bad} differ from the settings sheet")


def gap(rows, c, m, other="dead_reckoning"):
    g = np.array([rows[c, m][s]["rms"] - rows[c, other][s]["rms"] for s in SEEDS])
    boot = np.percentile(np.median(g[np.random.default_rng(1).integers(0, 20, (20000, 20))], axis=1), [2.5, 97.5])
    x = np.sort(g)
    return dict(mid=np.median(g), lo=x[5], hi=x[14], fails=int((g > 0).sum()), boot=boot)


def text(g):
    return f"{g['mid']:+.2f} [{g['lo']:+.2f}, {g['hi']:+.2f}] (bootstrap [{g['boot'][0]:+.2f}, {g['boot'][1]:+.2f}])"


def compare(path, rows):
    count, wrong, seen = {}, [], set()

    def check(what, key, published, mine, digits=0):
        count[what] = count.get(what, 0) + 1
        if abs(float(published) - mine) > 0.5 * 10**-digits + 1e-9:
            wrong.append((what, *key, published, round(float(mine), digits + 2)))

    for line in open(path):
        if not line.startswith("| alias"):
            continue
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        key = c[0], c[1].replace("*(extra)*", "").strip()
        runs = [rows[key][s] for s in SEEDS]
        x = np.array([r["rms"] for r in runs])
        if len(c) == 11:
            seen.add(key)
            g = gap(rows, *key)
            check("median", key, c[2].split()[0], np.median(x), 1)
            check("p95 as the 19th of 20", key, c[3], np.sort(x)[18], 1)
            check("worst", key, c[4].split()[0], x.max(), 1)
            check("worst seed", key, re.search(r"\((\d+)\)", c[4])[1], SEEDS[int(x.argmax())])
            check("failures", key, c[5].split("/")[0], g["fails"])
            check("final drift", key, c[9], np.median([r["final"] for r in runs]), 1)
            if c[7] != "-":
                for what, p, m in zip(("paired median", "interval, low", "interval, high"), re.findall(r"-?\d+\.\d+", c[7]), (g["mid"], g["lo"], g["hi"]), strict=True):
                    check(what, key, p, m, 1)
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
    print(f"  {path.split('/')[-3]}: {len(seen)} of {len(rows)} cells, {sum(count.values())} values, mismatches beyond rounding: {len(wrong)}", *("\n     " + " ".join(map(str, w)) for w in wrong))


if __name__ == "__main__":
    online, prior = load(sys.argv[1]), load(sys.argv[2])
    settings(online, "online")
    settings(prior, "prior_map")
    result, by_boot = {}, {}

    def judge(rule, ok, boot=None):
        result[rule] = result.get(rule, True) and bool(ok)
        by_boot[rule] = by_boot.get(rule, True) and bool(ok if boot is None else boot)
        return f"rule {rule} {'holds' if ok else 'FAILS'}"

    for c in CONDITIONS:
        print(f"\n{c}")
        f2, f1, gated = (gap(online, c, m) for m in ("hypotheses", "mixture_null", "top1_gated"))
        cover = np.array([online[c, "hypotheses"][s]["cover3"] for s in SEEDS])
        said = []
        if c == "alias40_novel30":
            said.append(judge(2, f2["mid"] < 0 and not f2["lo"] > 0, f2["mid"] < 0 and not f2["boot"][0] > 0))
        else:
            said.append(judge(1, f2["hi"] < 0, f2["boot"][1] < 0))
        said += [judge(3, f2["fails"] <= gated["fails"]), judge(4, cover.mean() >= 0.85)]
        u = {m: gap(online, c, m) for m in ("mean", "top1")}
        if c != "alias01_novel00":
            said.append(judge(5, all(v["lo"] > 0 for v in u.values())))
        p = gap(prior, c, "hypotheses")
        said.append(judge(7, p["hi"] < 0, p["boot"][1] < 0))
        if c in ("alias10_novel10", "alias40_novel30"):
            said.append(judge(8, f2["fails"] < f1["fails"]))
        print(f"  F2 minus dead reckoning    {text(f2)}; accepted {np.mean([online[c, 'hypotheses'][s]['accepted'] for s in SEEDS]):.1%}")
        print(f"  F1 minus dead reckoning    {text(f1)}\n  F2 minus F1                {text(gap(online, c, 'hypotheses', 'mixture_null'))}; F2 worse on {gap(online, c, 'hypotheses', 'mixture_null')['fails']} of 20")
        print(f"  fails of 20: F2 {f2['fails']}, F1 {f1['fails']}, gated {gated['fails']}; F2 coverage mean {cover.mean():.1%}, worst {cover.min():.0%} ({SEEDS[int(cover.argmin())]})")
        print("  ungated minus dead reckoning " + ", ".join(f"{m} {text(v)}" for m, v in u.items()))
        print(f"  surveyed map: F2 minus dead reckoning {text(p)}, fails {p['fails']}; minus F1 {text(gap(prior, c, 'hypotheses', 'mixture_null'))}")
        print("  " + ", ".join(said))
    print("\nexact intervals: " + ", ".join(f"rule {k} {'holds' if v else 'FAILS'}" for k, v in sorted(result.items())))
    print("bootstrap:       " + ", ".join(f"rule {k} {'holds' if v else 'FAILS'}" for k, v in sorted(by_boot.items())))
    print("\npublished tables")
    compare(sys.argv[3], online)
    compare(sys.argv[4], prior)
