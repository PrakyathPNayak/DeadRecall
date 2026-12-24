"""Why does the online mixture get lost? Exploratory, on tuning seeds: not a gate row.

    uv run python experiments/diagnose_online.py <finished phase1_online run> <out.json> [1|2|3]

Reuses the worlds, calibration and settings of the gate run and changes one thing at a time:
  as_run        nothing: must reproduce the gate row exactly
  quiet_lap1    memory is written but not queried during lap 1
  true_map      entries are stored at their true positions (oracle), so the map does not drift
Second round, after neither of those prevented it. All ignore memory in lap 1:
  quiet_none    quiet_lap1 with correlation "none" instead of "ci"
  quiet_true_ci, quiet_true_none
                quiet_lap1 on the true map: from lap 2 on, a correct and complete map
Third round, on the gated top-1 rows, for the question the re-score left open:
  gated_as_run  nothing: must reproduce the gate row exactly
  gated_right   a query returns nothing if its best match is wrong, judged by the truth
"""
import json
import os
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from deadrecall.arena import adapters, calibration  # noqa: E402
from deadrecall.arena.loop import LoopSettings, Plugins, estimate  # noqa: E402
from deadrecall.registry import build  # noqa: E402

CONDITIONS = ("alias10_novel10", "alias40_novel30")
ROUNDS = {
    "1": ("as_run", "quiet_lap1", "true_map"),
    "2": ("quiet_none", "quiet_true_ci", "quiet_true_none"),
    "3": ("gated_as_run", "gated_right"),
}


class Altered:
    """The real memory, with one intervention."""

    def __init__(self, memory, quiet_until, true_poses, judge=None):
        self.memory, self.quiet_until, self.true_poses = memory, quiet_until, true_poses
        self.judge, self.asked = judge, 0  # one query per observation, in order

    def query(self, appearance, prior, k, exclude_after):
        quiet = exclude_after + 20.0 < self.quiet_until  # the loop passes t - 20 s
        found = self.memory.query(appearance, prior, k, -1e18 if quiet else exclude_after)
        here, self.asked = self.asked, self.asked + 1
        if self.judge is not None and len(found):
            if np.hypot(*(self.judge[found.ids[0], :2] - self.judge[here, :2])) > 3.0:
                return self.memory.query(appearance, prior, k, -1e18)
        return found

    def write(self, entry):
        if self.true_poses is not None:
            entry = replace(entry, submap_id=-1, pose_in_submap=self.true_poses[entry.id],
                            cov=np.eye(3) * 1e-4)
        self.memory.write(entry)

    def apply_corrections(self, poses):
        return self.memory.apply_corrections({-1: np.zeros(3), **poses})


def one(job):
    root, condition, variant, seed = job
    method = "top1_gated" if "gated" in variant else "mixture_null"
    d = Path(root) / condition / method / f"seed_{seed}"
    config = json.loads((d / "status.json").read_text())["config"]
    log, truth = adapters.load_log(d / "log.npz"), adapters.load_truth(d / "truth.npz")
    true = truth.poses[log.obs_index]
    model = calibration.fit(config["appearance"], Path(root) / "calibration" / f"{condition}.npz")
    fusion = dict(config["fusion"])
    if fusion["name"] == "F1":
        fusion.setdefault("max_null", 1.0)  # what the first gate ran, before the option existed
    if variant.endswith("none"):
        fusion["correlation"] = "none"
    memory = Altered(build("memory", config["memory"]),
                     log.t[-1] / 3 if "quiet" in variant else -np.inf,
                     true if "true" in variant else None,
                     true if variant == "gated_right" else None)
    plugins = Plugins(*(adapters.make_proprio(config["proprio"], log) for _ in range(2)), memory,
                      build("decoder", config["decoder"], appearance_model=model),
                      build("fusion", fusion))
    steps = []
    estimate(log, plugins, LoopSettings(**config["loop"]),
             lambda **s: steps.append((*s["estimate"][:2], s["cov"][2, 2])))
    steps = np.array(steps)
    squared = np.sum((steps[:, :2] - true[:, :2]) ** 2, axis=1)
    return dict(condition=condition, variant=variant, seed=seed,
                rmse=float(np.sqrt(squared.mean())),
                laps=[float(np.sqrt(p.mean())) for p in np.array_split(squared, 3)],
                lost_heading=bool(steps[:, 2].max() > 0.25))


def main(root, out, which="1"):
    variants = ROUNDS[which]
    jobs = [(root, c, v, s) for c in CONDITIONS for v in variants for s in range(1000, 1020)]
    with Pool(4) as pool:
        rows = pool.map(one, jobs, 1)
    Path(out).write_text(json.dumps(rows, indent=0))
    for c in CONDITIONS:
        for v in variants:
            r = [x for x in rows if (x["condition"], x["variant"]) == (c, v)]
            e = np.array([x["rmse"] for x in r])
            print(f"{c} {v:15} median {np.median(e):6.1f} worst {e.max():6.1f}  "
                  f"laps {np.round(np.median([x['laps'] for x in r], axis=0), 1)}  "
                  f"heading sd over 0.5 rad: {sum(x['lost_heading'] for x in r)}/20")


if __name__ == "__main__":
    main(*sys.argv[1:])
