r"""Development runs of fusion F2 on stored gate worlds. Exploratory: not a gate row.

    uv run python experiments/develop_f2.py run <gate run dir> <out.jsonl> <variant> \
        <first seed> <last seed> [conditions]
    uv run python experiments/develop_f2.py report <out.jsonl> [<out.jsonl> ...]
    uv run python experiments/develop_f2.py compare <out.jsonl> <other.jsonl>

``run`` replays the online mixture of a finished gate run with another fusion rule: same worlds,
calibration, memory and decoder. Seeds may only come from ``tuning`` (1000-1019) and ``gate2``
(1100-1119); anything else is refused. Truth is used after a run has finished, to score it.
``conditions`` is a comma-separated list, by default all four.

Besides error and coverage, each row says how often a wrong pose went into memory, by lap:
  wrong_branch  another branch was more than 3 m closer to the truth than the one that was written
  silent        the written pose is outside its own 99% position ellipse
"""

import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from deadrecall.arena import adapters, calibration, metrics, stats  # noqa: E402
from deadrecall.arena.loop import LoopSettings, Plugins, estimate  # noqa: E402
from deadrecall.arena.scoring import SKIP_STEPS  # noqa: E402
from deadrecall.contracts import FusionResult  # noqa: E402
from deadrecall.registry import build  # noqa: E402

CONDITIONS = ("alias01_novel00", "alias04_novel10", "alias10_novel10", "alias40_novel30")
ALLOWED = {*range(1000, 1020), *range(1100, 1120)}
BASE = {"gate": 0.99, "correlation": "ci", "area": 10000}
VARIANTS = {
    "f1": {"name": "F1", "max_null": 0.5, **BASE},
    "f2": {"name": "F2", **BASE},
    "f2_every_look": {"name": "F2", "look_length": 0.0, **BASE},  # ablation: trap 1 ignored
    "f2_look_1.5": {"name": "F2", "look_length": 1.5, **BASE},  # sensitivity: half and double
    "f2_look_6": {"name": "F2", "look_length": 6.0, **BASE},
    "f2_wide": {"name": "F2", "prune": 1e-6, "max_branches": 200, **BASE},  # discards matter?
}


class Watched:
    """The fusion rule, unchanged, with its posterior and info kept for the scoring below."""

    def __init__(self, rule):
        self.rule, self.steps = rule, []

    def reset(self):
        self.rule.reset()

    def update(self, prior, measurement, context) -> FusionResult:
        out = self.rule.update(prior, measurement, context)
        self.steps.append((out.posterior.means[:, :2], out.posterior.best, out.info))
        return out


def one(job):
    root, condition, variant, seed, commit = job
    d = Path(root) / condition / "mixture_null" / f"seed_{seed}"
    config = json.loads((d / "status.json").read_text())["config"]
    log = adapters.load_log(d / "log.npz")
    model = calibration.fit(config["appearance"], Path(root) / "calibration" / f"{condition}.npz")
    fusion = Watched(build("fusion", VARIANTS[variant]))
    plugins = Plugins(*(adapters.make_proprio(config["proprio"], log) for _ in range(2)),
                      build("memory", config["memory"]),
                      build("decoder", config["decoder"], appearance_model=model), fusion)
    steps, clock = [], time.perf_counter()
    estimate(log, plugins, LoopSettings(**config["loop"]),
             lambda **s: steps.append((s["estimate"], s["cov"], s["accepted"])))
    seconds = time.perf_counter() - clock

    true = adapters.load_truth(d / "truth.npz").poses[log.obs_index]
    est, covs = np.array([s[0] for s in steps]), np.array([s[1] for s in steps])
    nees3, nees2 = metrics.nees(est, covs, true, 3), metrics.nees(est, covs, true, 2)
    wrong = []
    for (xy, best, _), at in zip(fusion.steps, true, strict=True):
        off = np.hypot(*(xy - at[:2]).T)
        wrong.append(off[best] - off.min() > 3.0)

    def laps(x):
        return [round(float(np.mean(p)), 4) for p in np.array_split(np.asarray(x, float), 3)]

    info = [i for *_, i in fusion.steps]
    return dict(
        condition=condition, variant=variant, seed=seed, commit=commit, fusion=VARIANTS[variant],
        rmse=metrics.ate(est, true),
        laps=[metrics.ate(a, b) for a, b in zip(np.array_split(est, 3), np.array_split(true, 3),
                                                strict=True)],
        dead_reckoning=dead_reckoning(root, condition, seed),
        coverage3=metrics.coverage(nees3[SKIP_STEPS:], 3),
        coverage2=metrics.coverage(nees2[SKIP_STEPS:], 2),
        accepted=float(np.mean([s[2] for s in steps])),
        moved=float(np.mean([i.get("moved", False) for i in info])),
        branches=float(np.mean([i.get("branches", 1) for i in info])),
        heaviest=float(np.mean([i.get("heaviest", 1.0) for i in info])),
        discarded=float(np.mean([i.get("discarded", 0.0) for i in info])),
        discarded_total=float(np.sum([i.get("discarded", 0.0) for i in info])),
        capped_total=float(np.sum([i.get("capped", 0.0) for i in info])),
        reported_sd=float(np.median(np.sqrt(covs[:, 0, 0] + covs[:, 1, 1]))),
        discarded_worst=float(np.max([i.get("discarded", 0.0) for i in info])),
        wrong_branch=laps(wrong), silent=laps(nees2 > chi2.ppf(0.99, 2)), seconds=seconds,
    )


def dead_reckoning(root, condition, seed):
    with open(Path(root) / "scores.csv") as f:
        names = f.readline().strip().split(",")
        for line in f:
            row = dict(zip(names, line.rstrip("\n").split(","), strict=False))
            if (row["condition"], row["method"], row["seed"]) == (
                condition, "dead_reckoning", str(seed)
            ):
                return float(row["ate"])
    raise KeyError((condition, seed))


def run(root, out, variant, first, last, conditions=None):
    seeds = range(int(first), int(last) + 1)
    chosen = conditions.split(",") if conditions else CONDITIONS
    if not set(seeds) <= ALLOWED:
        raise SystemExit("only seeds 1000-1019 and 1100-1119 may be used for development")

    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()

    commit = git("rev-parse", "--short", "HEAD")
    commit += "-dirty" if git("status", "--porcelain") else ""
    jobs = [(root, c, variant, s, commit) for s in seeds for c in chosen[::-1]]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Pool(2) as pool, open(out, "a") as f:
        for row in pool.imap_unordered(one, jobs, 1):
            f.write(json.dumps(row) + "\n")
            f.flush()


def report(*files):
    rows = [json.loads(line) for name in files for line in open(name)]
    for c in CONDITIONS:
        for v in dict.fromkeys(r["variant"] for r in rows):
            r = [x for x in rows if (x["condition"], x["variant"]) == (c, v)]
            if not r:
                continue
            e, dr = (np.array([x[k] for x in r]) for k in ("rmse", "dead_reckoning"))
            c3 = np.array([x["coverage3"] for x in r])

            def mean(k, r=r):
                return np.round(np.mean([x[k] for x in r], axis=0), 3)

            extra = {k: np.round(np.median([x[k] for x in r]), 3) for k in
                     ("discarded_total", "capped_total", "reported_sd") if k in r[0]}
            print(f"{c[:7]} {v:14} n {len(r)} median {np.median(e):5.1f} worst {e.max():5.1f} "
                  f"({r[int(e.argmax())]['seed']}) DR {np.median(dr):4.1f} "
                  f"paired {np.median(e - dr):5.1f} fail {(e > dr).sum():2d}/{len(r)} "
                  f"cov3 {c3.mean():.2f} ({c3.min():.2f}) cov2 {mean('coverage2'):.2f} "
                  f"moved {mean('moved'):.2f} branches {mean('branches'):.1f} "
                  f"top {mean('heaviest'):.2f} lost {mean('discarded'):.4f} "
                  f"wrong {mean('wrong_branch')} silent {mean('silent')} "
                  f"laps {np.round(np.median([x['laps'] for x in r], axis=0), 1)} "
                  f"s {np.median([x['seconds'] for x in r]):.0f} "
                  f"{extra}")


def compare(file, other):
    """Paired differences by seed block, with the statistic the gates use."""
    a, b = ({(r["condition"], r["seed"]): r for r in map(json.loads, open(f))}
            for f in (file, other))
    for c in CONDITIONS:
        for block in ((10,), (11,), (10, 11)):
            keys = sorted(k for k in a.keys() & b.keys() if k[0] == c and k[1] // 100 in block)
            if not keys:
                continue
            x, y, dr = (np.array([r[k][n] for k in keys]) for r, n in
                        ((a, "rmse"), (b, "rmse"), (a, "dead_reckoning")))
            print(f"{c[:7]} {'+'.join(f'{i}00s' for i in block):11} n {len(keys)}  "
                  "minus dead reckoning {:5.2f} [{:.2f}, {:.2f}]  "
                  "minus other {:5.2f} [{:.2f}, {:.2f}]  ".format(
                      *stats.paired_difference(x, dr), *stats.paired_difference(x, y))
                  + f"failures {(x > dr).sum()} against {(y > dr).sum()}")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "run":
        run(*(args if len(args) in (5, 6) else sys.exit(__doc__)))
    else:
        {"report": report, "compare": compare}[command](*args)
