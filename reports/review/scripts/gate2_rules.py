"""The seven rules of the second gate, from my own rows (gate_rescore.py read).

    uv run python reports/review/scripts/gate2_rules.py <online rows.jsonl> <prior map rows.jsonl>

Rule 6 was settled on the tuning seeds and is judged in the report, not here.
Intervals: percentile bootstrap of the median paired difference, 20000 draws over the 20 seeds.
"""
import json
import sys
import numpy as np

CONDITIONS = {"alias01_novel00": (1, 0.0), "alias04_novel10": (4, 0.1), "alias10_novel10": (10, 0.1), "alias40_novel30": (40, 0.3)}
SEEDS = list(range(1100, 1120))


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
    f1 = lambda m, c=cor: {"name": "F1", "max_null": m, "gate": 0.99, "correlation": c, "area": 10000}  # noqa: E731
    d3 = {"name": "D3", "place_prior": prior, "area": 10000}
    want = {"dead_reckoning": (None, None), "mean": ({"name": "D1", "include_spread": False}, f0(1.0)), "top1": ({"name": "D0"}, f0(1.0)),
            "top1_gated": ({"name": "D0"}, f0(0.99)), "mixture_null": (d3, f1(0.5)), "mixture_null_plain": (d3, f1(1.0)),
            "mixture_null_uncorrected": (d3, f1(0.5, "none"))}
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


def gap(rows, c, m):
    g = np.array([rows[c, m][s]["rms"] - rows[c, "dead_reckoning"][s]["rms"] for s in SEEDS])
    boot = np.median(g[np.random.default_rng(1).integers(0, 20, (20000, 20))], axis=1)
    return np.median(g), *np.percentile(boot, [2.5, 97.5]), int((g > 0).sum())


if __name__ == "__main__":
    online, prior = load(sys.argv[1]), load(sys.argv[2])
    settings(online, "online")
    settings(prior, "prior_map")
    result = {k: True for k in (1, 2, 3, 4, 5, 7)}
    for c in CONDITIONS:
        print(f"\n{c}")
        mid, lo, hi, fails = gap(online, c, "mixture_null")
        gated = gap(online, c, "top1_gated")
        cover = np.array([online[c, "mixture_null"][s]["cover3"] for s in SEEDS])
        acted = [online[c, "mixture_null"][s]["accepted"] for s in SEEDS]
        ok = {}
        if c != "alias40_novel30":
            ok[1] = hi < 0
        else:
            ok[2] = mid < 0 and not lo > 0
        ok[3] = fails <= gated[3]
        ok[4] = cover.mean() >= 0.85
        print(f"  mixture minus dead reckoning {mid:+.2f} [{lo:+.2f}, {hi:+.2f}]; fails {fails}/20, gated {gated[3]}/20; coverage mean {cover.mean():.1%}, "
              f"median {np.median(cover):.0%}, worst {cover.min():.0%} ({SEEDS[int(cover.argmin())]}); accepted, mean {np.mean(acted):.1%}, median {np.median(acted):.1%}")
        print(f"  gated minus dead reckoning   {gated[0]:+.2f} [{gated[1]:+.2f}, {gated[2]:+.2f}]")
        u = {m: gap(online, c, m) for m in ("mean", "top1")}
        print("  ungated minus dead reckoning " + ", ".join(f"{m} {v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]" for m, v in u.items()))
        if c != "alias01_novel00":
            ok[5] = all(v[1] > 0 for v in u.values())
        p = gap(prior, c, "mixture_null")
        ok[7] = p[2] < 0
        print(f"  surveyed map, mixture        {p[0]:+.2f} [{p[1]:+.2f}, {p[2]:+.2f}], fails {p[3]}/20")
        print("  " + ", ".join(f"rule {k} {'holds' if v else 'FAILS'}" for k, v in ok.items()))
        for k, v in ok.items():
            result[k] &= bool(v)
    print("\n" + ", ".join(f"rule {k}: {'holds' if v else 'FAILS'}" for k, v in result.items()))
