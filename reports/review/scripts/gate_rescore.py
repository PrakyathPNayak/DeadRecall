"""Re-score the Phase 1 gate from raw files. Imports nothing from deadrecall.arena.

    PROCESSES=3 uv run python reports/review/scripts/gate_rescore.py read <runs folder> <out.jsonl>
    uv run python reports/review/scripts/gate_rescore.py table <out.jsonl>

Error: RMS over the observation times of the distance between estimated and true position, unaligned.
Failure: that error is larger than dead reckoning's on the same seed.
Trusted match: the update was accepted and one candidate has more responsibility than null. It is false
if the place where that entry was really written is over 3 m from where the robot really is.
Coverage: share of steps whose true pose is inside the reported 95% region, without the first 10 steps.
"""
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

CHI3, CHI2 = 7.814727903251179, 5.991464547107979
ONLINE_MAIN = ["dead_reckoning", "mean", "top1", "top1_gated", "mixture_null"]


def digest(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def inside(e, cov, bound):
    return float(np.mean(np.einsum("ni,ni->n", e, np.linalg.solve(cov, e[..., None])[..., 0])[10:] <= bound))


def read(folder):
    folder = Path(folder)
    condition, method, seed = folder.parts[-3:]
    row = dict(condition=condition, method=method, seed=int(seed.split("_")[1]))
    status = json.loads((folder / "status.json").read_text())
    row |= {k: status.get(k) for k in ("state", "commit", "dirty", "attempt", "python", "numpy", "seed")}
    row["config"] = status["config"]
    row["calibration"] = (status.get("calibration") or {}).get("digest")
    with np.load(folder / "log.npz") as f, np.load(folder / "truth.npz") as g:
        index, n = f["obs_index"], len(f["t"])
        row["log"] = digest([f[k] for k in ("t", "v", "omega", "obs_index", "appearance")])
        row["odometry"] = digest([f[k] for k in ("t", "v", "omega")])
        true, novel = g["poses"][index], g["obs_novel"]
        assert len(g["poses"]) == n
    where = {i: true[i, :2] for i in range(len(true))}
    if (folder / "oracle_map.npz").exists():
        with np.load(folder / "oracle_map.npz") as f:
            row["map"] = digest([f["ids"], f["poses"], f["appearance"]])
            where |= dict(zip(f["ids"].tolist(), f["poses"][:, :2], strict=True))
    steps = [json.loads(line) for line in (folder / "telemetry.jsonl").open()]
    assert [s["i"] for s in steps] == list(range(len(true)))
    est, cov = np.array([s["estimate"] for s in steps]), np.array([s["cov"] for s in steps])
    e = est - true
    e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
    d = np.hypot(e[:, 0], e[:, 1])
    row |= dict(rms=float(np.sqrt(np.mean(d**2))), final=float(d[-1]), lap=[float(np.sqrt(np.mean(x**2))) for x in np.array_split(d, 3)],
                cover3=inside(e, cov, CHI3), cover2=inside(e[:, :2], cov[:, :2, :2], CHI2), steps=len(true),
                novel=float(novel.mean()), accepted=float(np.mean([s["accepted"] for s in steps])))
    trusted = false = 0
    for i, s in enumerate(steps):
        r = s["responsibilities"]
        if s["accepted"] and r and max(r) > s["null_weight"]:
            j = s["candidates"]["ids"][int(np.argmax(r))]
            trusted += 1
            false += bool(np.hypot(*(where[j] - true[i, :2])) > 3)
    row |= dict(trusted=trusted, false=false)
    return row


def table(path):
    rows = [json.loads(line) for line in open(path)]
    name = rows[0]["config"]["experiment"]
    print(f"{name}: {len(rows)} runs; states {sorted({r['state'] for r in rows})}; commits {({r['commit'][:7] for r in rows})}; "
          f"dirty {({r['dirty'] for r in rows})}; attempts {({r['attempt'] for r in rows})}; steps {({r['steps'] for r in rows})}")
    for key, group in (("log", ("condition", "seed")), ("odometry", ("seed",)), ("map", ("condition", "seed")), ("calibration", ("condition",))):
        seen = {}
        for r in rows:
            if r.get(key):
                seen.setdefault(tuple(r[g] for g in group), set()).add(r[key])
        print(f"  one {key} per {' x '.join(group)}: {all(len(v) == 1 for v in seen.values())} ({len(seen)} groups, {len(set().union(*seen.values())) if seen else 0} distinct)")
    rng = np.random.default_rng(0)
    for c in sorted({r["condition"] for r in rows}):
        by = {}
        for r in rows:
            if r["condition"] == c:
                by.setdefault(r["method"], {})[r["seed"]] = r
        base = by["dead_reckoning"]
        print(f"\n{c}\n  {'method':25s} n  median    p95  worst (seed) fail | minus dead reckoning, median [95%]  | false/trusted       rate  | cover3 cover2 | median by lap")
        for m in ONLINE_MAIN + sorted(set(by) - set(ONLINE_MAIN)):
            runs = by[m]
            seeds = sorted(runs)
            assert len(seeds) == 20 and seeds == list(range(seeds[0], seeds[0] + 20)) and seeds == sorted(base)
            x = np.array([runs[s]["rms"] for s in seeds])
            g = x - np.array([base[s]["rms"] for s in seeds])
            boot = np.median(g[rng.integers(0, 20, (10000, 20))], axis=1)
            t, f = (sum(r[k] for r in runs.values()) for k in ("trusted", "false"))
            lap = np.median([r["lap"] for r in runs.values()], axis=0)
            print(f"  {m:25s} {len(x)} {np.median(x):6.2f} {np.percentile(x, 95):6.1f} {x.max():6.1f} ({seeds[int(x.argmax())]}) {np.mean(g > 0):4.0%} |"
                  f" {np.median(g):+7.2f} [{np.percentile(boot, 2.5):+7.2f}, {np.percentile(boot, 97.5):+7.2f}] | {f:6d}/{t:6d} {f / t if t else float('nan'):6.1%} |"
                  f" {np.mean([r['cover3'] for r in runs.values()]):5.2f}  {np.mean([r['cover2'] for r in runs.values()]):5.2f} | " + " ".join(f"{v:5.1f}" for v in lap))


if __name__ == "__main__":
    if sys.argv[1] == "read":
        folders = sorted(Path(sys.argv[2]).glob("*/*/seed_*"))
        with Pool(int(os.environ.get("PROCESSES", "1"))) as pool, open(sys.argv[3], "w") as out:
            for row in pool.imap(read, folders, 4):
                out.write(json.dumps(row) + "\n")
    else:
        table(sys.argv[2])
