"""Where is pose coverage lost? From raw telemetry, log and truth.

    uv run python reports/review/scripts/gate2_coverage.py <online runs> <condition> [method] [seeds to trace]

Every step is outside or inside the reported 95% region. Each spell outside is charged to the step that began
it, by what that step did:
  wrong place    accepted, and the leading entry was written over 3 m from the robot
  bad entry      accepted, right place, but the entry's stored position was over 3 of its own sds off
  right match    accepted, right place, honest entry
  odometry       nothing was accepted on that step
A spell begun by odometry can still be the late result of an earlier update, so the last accepted wrong
match before it is reported too: "after wrong" counts such spells within 60 s of one.
"""
import json
import sys
from pathlib import Path
import numpy as np

root, c = Path(sys.argv[1]), sys.argv[2]
method = sys.argv[3] if len(sys.argv) > 3 else "mixture_null"
trace = [int(s) for s in sys.argv[4].split(",")] if len(sys.argv) > 4 else []


def load(m, seed):
    d = root / c / m / f"seed_{seed}"
    with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
        true, t = g["poses"][f["obs_index"]], f["t"][f["obs_index"]]
    s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
    x, P = np.array([a["estimate"] for a in s]), np.array([a["cov"] for a in s])
    e = x - true
    e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
    nees = np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])
    return s, true, t, x, P, e, nees


seeds = sorted(int(p.name[5:]) for p in (root / c / method).glob("seed_*"))
kinds = ["wrong place", "bad entry", "right match", "odometry"]
trust = []  # leading responsibility, right place, before the error first passed 10 m
totals, late, cover, base = dict.fromkeys(kinds, 0), 0, [], []
print(f"{c} {method}\nseed   rms  coverage | dead reckoning rms, coverage | right wrong trusted | first outside, s | steps outside, by what began the spell")
for seed in seeds:
    s, true, t, x, P, e, nees = load(method, seed)
    b = load("dead_reckoning", seed)
    out = nees > 7.814727903251179
    n, what, last, lost, rw = len(s), None, -1e9, dict.fromkeys(kinds, 0), [0, 0]
    events = []
    for i in range(n):
        kind = "odometry"
        r = s[i]["responsibilities"]
        if s[i]["accepted"] and r:
            j = s[i]["candidates"]["ids"][int(np.argmax(r))]
            gap = np.hypot(*(true[j, :2] - true[i, :2]))
            z = e[j, :2] @ np.linalg.solve(P[j, :2, :2], e[j, :2])
            kind = "wrong place" if gap > 3 else "bad entry" if z > 9 else "right match"
            rw[int(gap > 3)] += 1
            if max(r) > s[i]["null_weight"]:
                trust.append((max(r), gap <= 3, np.hypot(*e[:i, :2].T).max() <= 10))
            before = np.hypot(*e[i - 1, :2])
            events.append((t[i], kind, gap, max(r), s[i]["null_weight"], before, np.hypot(*e[i, :2]), nees[i - 1], nees[i], np.sqrt(P[i, 2, 2])))
            if kind == "wrong place":
                last = t[i]
        if i < 10:
            continue
        if out[i]:
            if not out[i - 1] or what is None:
                what = kind
                late_now = kind == "odometry" and t[i] - last <= 60
            lost[what] += 1
            late += late_now
        else:
            what = None
    for k in kinds:
        totals[k] += lost[k]
    cover.append(1 - out[10:].mean())
    base.append(1 - (b[6] > 7.814727903251179)[10:].mean())
    first = f"{t[10 + int(out[10:].argmax())]:6.0f}" if out[10:].any() else "     -"
    print(f"{seed} {np.sqrt(np.mean(np.sum(e[:, :2] ** 2, 1))):5.1f}   {cover[-1]:6.1%}  | {np.sqrt(np.mean(np.sum(b[5][:, :2] ** 2, 1))):5.1f}   {base[-1]:6.1%} | {rw[0]:5d} {rw[1]:5d} | {first} | "
          + ", ".join(f"{k} {v}" for k, v in lost.items() if v))
    if seed in trace:
        for v in events:
            if abs(v[6] - v[5]) > 1 or (v[8] > 7.81 and v[7] <= 7.81):
                print(f"      {v[0]:6.0f} s  {v[1]:11s} written {v[2]:5.1f} m away, resp {v[3]:.2f}, null {v[4]:.2f}: error {v[5]:5.1f} -> {v[6]:5.1f} m, NEES {v[7]:6.1f} -> {v[8]:6.1f}, heading sd {v[9]:.3f}")
cover, base = np.array(cover), np.array(base)
boot = cover[np.random.default_rng(0).integers(0, len(cover), (20000, len(cover)))].mean(1)
whole = sum(totals.values())
print(f"mean {cover.mean():.1%} [{np.percentile(boot, 2.5):.1%}, {np.percentile(boot, 97.5):.1%}], median {np.median(cover):.1%}; seeds under 85%: {(cover < 0.85).sum()}, under 50%: {(cover < 0.5).sum()}"
      f"; dead reckoning mean {base.mean():.1%}")
order = np.sort(cover)
print("mean without the worst 1, 2, 3, 4, 5 seeds: " + ", ".join(f"{order[k:].mean():.1%}" for k in range(1, 6)))
print(f"steps outside: {whole}; " + ", ".join(f"{k} {v / whole:.0%}" for k, v in totals.items()) + f"; after wrong (part of odometry) {late / whole:.0%}")
trust = np.array(trust, float)
for name, a in (("all steps", trust), ("before the error first passes 10 m", trust[trust[:, 2] == 1])):
    print(f"trusted matches, {name}: {len(a)}, claimed right {a[:, 0].mean():.0%}, really right {a[:, 1].mean():.0%}; by claim "
          + ", ".join(f"{lo:.2f}-{hi:.2f}: {len(b)} steps {b[:, 0].mean():.0%} {b[:, 1].mean():.0%}" for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.0001))
                      if len(b := a[(a[:, 0] >= lo) & (a[:, 0] < hi)])))
