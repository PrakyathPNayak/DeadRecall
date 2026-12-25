"""How much could three attempts have helped by luck? From the scored rows of all three gates.

    uv run python reports/review/scripts/gate3_luck.py <gate 2 online rows> <gate 3 online rows> <f2 development rows.jsonl>

1. F2 on the seeds it was developed on, against the unseen gate seeds: a method chosen by luck falls back.
2. If the true chance that F2 loses to dead reckoning were p, how often would 20 fresh seeds show this few losses?
   Given for the count seen, with the exact upper 95% limit, for one test and corrected for three (Bonferroni).
3. The seed-paired sign test of F2 against dead reckoning and against F1, raw and times three.
4. Pass rate: 20 seeds drawn with replacement from the gate's own 20, all rules judged on each draw.
5. How hard gate 3's seeds were: dead reckoning, F1 and gated top-1 on each gate.
"""
import json
import sys
import numpy as np
from scipy.stats import beta, binom

C = ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30")


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows.setdefault((r["condition"], r["method"]), {})[r["seed"]] = r
    return rows


g2, g3 = load(sys.argv[1]), load(sys.argv[2])
dev = {}
for line in open(sys.argv[3]):
    r = json.loads(line)
    if r["variant"] == "f2":
        dev.setdefault((r["condition"], r["seed"] // 100), []).append(r)
rms = lambda g, c, m: np.array([g[c, m][s]["rms"] for s in sorted(g[c, m])])  # noqa: E731
print("1. F2: median error, paired difference from dead reckoning, failures, mean coverage")
for c in C:
    line = f"   {c}: "
    for block in (10, 11):
        r = dev[c, block]
        e, d = (np.array([x[k] for x in r]) for k in ("rmse", "dead_reckoning"))
        line += f"{block}00s {np.median(e):.1f}, {np.median(e - d):+.1f}, {(e > d).sum()}/20, {np.mean([x['coverage3'] for x in r]):.0%} | "
    e, d = rms(g3, c, "hypotheses"), rms(g3, c, "dead_reckoning")
    print(line + f"gate 3 {np.median(e):.1f}, {np.median(e - d):+.1f}, {(e > d).sum()}/20, {np.mean([x['cover3'] for x in g3[c, 'hypotheses'].values()]):.0%}")
print("2 and 3.")
for c in C:
    e = rms(g3, c, "hypotheses")
    for other in ("dead_reckoning", "mixture_null"):
        k = int((e > rms(g3, c, other)).sum())
        p = 2 * binom.cdf(min(k, 20 - k), 20, 0.5)
        print(f"   {c}: F2 loses to {other:14s} on {k:2d}/20; true rate at most {beta.ppf(.975, k + 1, 20 - k):.0%} (three tries: {beta.ppf(1 - .025 / 3, k + 1, 20 - k):.0%}); sign test p {min(p, 1):.1e}, times three {min(3 * p, 1):.1e}")
rng = np.random.default_rng(3)
draws, passed, by_rule = 4000, 0, dict.fromkeys((1, 2, 3, 4, 5, 8), 0)
table = {(c, m): rms(g3, c, m) for c in C for m in ("hypotheses", "mixture_null", "top1_gated", "mean", "top1", "dead_reckoning")}
cover = {c: np.array([g3[c, "hypotheses"][s]["cover3"] for s in sorted(g3[c, "hypotheses"])]) for c in C}
for _ in range(draws):
    i = rng.integers(0, 20, 20)
    ok = dict.fromkeys(by_rule, True)
    for c in C:
        d = {m: table[c, m][i] - table[c, "dead_reckoning"][i] for m in ("hypotheses", "mixture_null", "top1_gated", "mean", "top1")}
        s, lost = np.sort(d["hypotheses"]), {m: (v > 0).sum() for m, v in d.items()}
        if c == C[3]:
            ok[2] &= np.median(s) < 0 and s[5] <= 0
        else:
            ok[1] &= s[14] < 0
        ok[3] &= lost["hypotheses"] <= lost["top1_gated"]
        ok[4] &= cover[c][i].mean() >= 0.85
        if c != C[0]:
            ok[5] &= all(np.sort(d[m])[5] > 0 for m in ("mean", "top1"))
        if c in C[2:]:
            ok[8] &= lost["hypotheses"] < lost["mixture_null"]
    for k, v in ok.items():
        by_rule[k] += bool(v)
    passed += all(ok.values())
print(f"4. resampled gates that pass every online rule: {passed / draws:.0%}; by rule " + ", ".join(f"{k}: {v / draws:.0%}" for k, v in by_rule.items()))
print("   share of dead reckoning's median error that F2 removes: 1000s | 1100s | gate 3")
for c in C:
    parts = [1 - np.median([x["rmse"] for x in dev[c, b]]) / np.median([x["dead_reckoning"] for x in dev[c, b]]) for b in (10, 11)]
    parts.append(1 - np.median(rms(g3, c, "hypotheses")) / np.median(rms(g3, c, "dead_reckoning")))
    worst = [max(x["rmse"] for x in dev[c, b]) for b in (10, 11)] + [rms(g3, c, "hypotheses").max()]
    base = [max(x["dead_reckoning"] for x in dev[c, b]) for b in (10, 11)] + [rms(g3, c, "dead_reckoning").max()]
    print(f"   {c}: " + " | ".join(f"{v:.0%}" for v in parts) + "; worst seed, F2 " + " | ".join(f"{v:.1f}" for v in worst) + ", dead reckoning " + " | ".join(f"{v:.1f}" for v in base))
print("5. median error (failures of 20): gate 2 | gate 3")
for c in C:
    print(f"   {c}: " + "; ".join(f"{m} " + " | ".join(f"{np.median(rms(g, c, m)):.1f} ({(rms(g, c, m) > rms(g, c, 'dead_reckoning')).sum()})" for g in (g2, g3)) for m in ("dead_reckoning", "mixture_null", "top1_gated")))
p = binom.cdf(5, 20, 0.5)
print(f"6. a method that is no better than dead reckoning passes rule 1 in one condition with chance {p:.1%}, whatever the error distribution;"
      f" in at least one of three independent gates with chance at most {1 - (1 - p)**3:.1%}, even if x1, x4 and x10 always agreed")
