"""Pilots B and C: recall of position-aware keys when the query position has drifted.

    uv run python experiments/pilot_b.py run runs/pilot_b            # about 3 minutes, 3 processes
    uv run python experiments/pilot_b.py table runs/pilot_b
    uv run python experiments/pilot_b.py noise 0.05                  # K0 recall@1 on seed 900
"""

import json
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from deadrecall.contracts import Belief, MemoryEntry  # noqa: E402
from deadrecall.registry import build  # noqa: E402

CONFIG = Path(__file__).parents[1] / "configs" / "experiments" / "pilot_b.yaml"


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_world(rng, places, group, side, dim, distinct, noise):
    """Positions, place descriptors and a function that observes a place with fresh noise."""
    xy = rng.uniform(-side / 2, side / 2, (places, 2))
    look = rng.permutation(places) // group
    prototype = unit(rng.normal(size=(look.max() + 1, dim)))
    place = unit(prototype[look] + distinct * unit(rng.normal(size=(places, dim))))
    return xy, place, lambda i: unit(place[i] + noise * rng.normal(size=(len(i), dim)))


def fill(key, xy, descriptors):
    memory = build("memory", {"name": "standard", "key": dict(key)})
    memory.apply_corrections({0: np.zeros(3)})
    for i, (p, a) in enumerate(zip(xy, descriptors, strict=True)):
        memory.write(MemoryEntry(i, a, 0, np.array([*p, 0.0]), 0.01 * np.eye(3), float(i)))
    return memory


def recall(memory, seen, truth, guess, reported_std, k, radius):
    top1 = topk = 0
    cov = np.diag([reported_std**2, reported_std**2, 0.01])
    for a, x, g in zip(seen, truth, guess, strict=True):
        c = memory.query(a, Belief.single([*g, 0.0], cov), k, np.inf)
        ok = np.linalg.norm(c.poses[:, :2] - x, axis=1) <= radius
        top1 += bool(ok[:1].any())
        topk += bool(ok.any())
    return top1 / len(seen), topk / len(seen)


def run_seed(job):
    cfg, seed = job
    rng = np.random.default_rng(seed)
    xy, place, observe = make_world(rng, **cfg["world"])
    stored = observe(np.arange(len(xy)))
    target = rng.choice(len(xy), cfg["queries"], replace=False)
    seen, truth = observe(target), xy[target]
    error = rng.normal(size=truth.shape)  # the same draws at every drift level and for every key
    rows = []
    for label, key in cfg["keys"].items():
        memory = fill(key, xy, stored)
        blind = label == "K0"  # ignores the prior, so one evaluation serves every condition
        first = None
        for ratio in cfg["cov_std_ratio"]:
            for drift in cfg["drift"]:
                if not (blind and first):
                    first = recall(memory, seen, truth, truth + drift * error,
                                   ratio * drift + 1e-3, cfg["k"], cfg["radius"])
                rows.append(dict(pilot="B", seed=seed, key=label, ratio=ratio, drift=drift,
                                 recall1=first[0], recall10=first[1]))
    same = np.tile(unit(np.ones(cfg["world"]["dim"])), (len(xy), 1))
    for label in ("K1", "K2"):  # Pilot C: position only, as every place looks identical
        memory = fill(cfg["keys"][label], xy, same)
        for growth in cfg["growth"]:
            if growth > 1:
                far = np.array([growth * np.abs(xy).max(), 0.0, 0.0])
                memory.write(MemoryEntry(-1, -same[0], 0, far, np.eye(3), 1e9))
            r = recall(memory, same[target], truth, truth, 1e-3, cfg["k"], cfg["radius"])
            rows.append(dict(pilot="C", seed=seed, key=label, growth=growth,
                             recall1=r[0], recall10=r[1]))
    return rows


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def run(out):
    cfg = yaml.safe_load(CONFIG.read_text())
    seeds = range(cfg["seeds"]["start"], cfg["seeds"]["start"] + cfg["seeds"]["count"])
    with Pool(3) as pool:
        rows = [r for part in pool.map(run_seed, [(cfg, s) for s in seeds], 1) for r in part]
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(config=cfg, commit=git("rev-parse", "HEAD"), dirty=bool(git("status", "--short")))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def interval(values, n=4000):
    """Mean with a bootstrap 95% interval over seeds."""
    v = np.asarray(values)
    draws = v[np.random.default_rng(0).integers(0, len(v), (n, len(v)))].mean(axis=1)
    return v.mean(), *np.percentile(draws, [2.5, 97.5])


def table(out):
    meta = json.loads((out / "meta.json").read_text())
    rows = [json.loads(line) for line in (out / "rows.jsonl").open()]
    cfg = meta["config"]
    print(f"commit {meta['commit'][:7]}{' (dirty)' if meta['dirty'] else ''}")
    for ratio in cfg["cov_std_ratio"]:
        for metric in ("recall1", "recall10"):
            print(f"\nPilot B, {metric}, reported/true std = {ratio}: mean [95% interval]")
            print("| key |" + "".join(f" {d} m |" for d in cfg["drift"]))
            print("|---|" + "---|" * len(cfg["drift"]))
            for key in cfg["keys"]:
                cells = []
                for d in cfg["drift"]:
                    m, lo, hi = interval([r[metric] for r in rows if r["pilot"] == "B" and
                                          (r["key"], r["ratio"], r["drift"]) == (key, ratio, d)])
                    cells.append(f" {m:.2f} [{lo:.2f}, {hi:.2f}] |")
                print(f"| {key} |" + "".join(cells))
    print("\nPilot C, position-only recall@1")
    for key in ("K1", "K2"):
        for g in cfg["growth"]:
            m, lo, hi = interval([r["recall1"] for r in rows if r["pilot"] == "C" and
                                  (r["key"], r["growth"]) == (key, g)])
            print(f"  {key} growth x{g}: {m:.2f} [{lo:.2f}, {hi:.2f}]")


def noise_check(noise):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["world"]["noise"] = noise
    rng = np.random.default_rng(900)
    xy, _, observe = make_world(rng, **cfg["world"])
    stored, target = observe(np.arange(len(xy))), rng.choice(len(xy), 1500, replace=False)
    best = np.argmax(observe(target) @ stored.T, axis=1)
    return np.mean(np.linalg.norm(xy[best] - xy[target], axis=1) <= cfg["radius"])


if __name__ == "__main__":
    command, arg = sys.argv[1:]
    if command == "noise":
        print(f"noise {arg}: K0 recall@1 = {noise_check(float(arg)):.3f}")
    else:
        {"run": run, "table": table}[command](Path(arg))
