"""Attack F2. Replays saved gate logs through src/'s own loop, keeping every branch.

    PROCESSES=3 uv run python reports/review/scripts/gate3_f2.py <mode> <runs folder> <condition> <first seed> <variant,...>

mode is online or prior_map. The estimator is given log.npz, the calibration samples and, for prior_map, the
surveyed map. truth.npz is opened afterwards, to score. Seeds 1200-1219 may only be replayed as they ran
("same"); every other variant is refused there. Variants:
  same      F2 as in the gate; the largest gap to the logged poses and covariances is printed
  f1        F1 with max_null 0.5, as in the gate
  own       the loop reports and stores the covariance of the heaviest branch alone, as before F2
  nomerge   merge_sigma 0
  mean      merged branches take their weighted mean pose, instead of the heavier one's
  match     merged branches take the pose of the heaviest match child in the group, if there is one
  look0     look_length 0: every look counts in full
  one       max_branches 1: the look discount without holding hypotheses
  one_look0 both
Printed: error, failures, coverage at 50, 80 and 95% of the reported Gaussian, the same for the heaviest
branch alone and for the whole mixture (highest-density region, 400 samples, every 10th step), position sd,
and the mean log density of the true position (higher is better; vagueness costs as much as error).
"""
import json
import os
import sys
import types
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2
from deadrecall.arena import adapters, calibration, loop, oracle
from deadrecall.estimation._gaussian import residual
from deadrecall.registry import build

ROW = {"online": "hypotheses", "prior_map": "hypotheses"}
LEVELS = (0.5, 0.8, 0.95)


def own(belief):
    b = belief.best
    return np.array(belief.means[b], float), np.array(belief.covs[b], float)


def reducer(rule, pose, count):
    """F2's _reduce written again. ``pose`` says whose pose a merged group keeps."""
    def reduce(self, means, covs, weights):
        parents = rule.parents
        kind = np.arange(len(weights)) >= parents  # False: null child, True: match child
        order = np.argsort(-weights, kind="stable")
        left, groups = list(order), []
        det = np.linalg.slogdet(covs)[1]
        while left:
            lead = left.pop(0)
            if weights[lead] <= 0:
                continue
            group = [lead]
            if self.merge_sigma > 0 and left:
                rest = np.array(left)
                d = residual(means[rest], means[lead])
                mid = (covs[rest] + covs[lead]) / 2
                far = np.einsum("ni,ni->n", d, np.linalg.solve(mid, d[..., None])[..., 0]) / 8 + (np.linalg.slogdet(mid)[1] - (det[rest] + det[lead]) / 2) / 2
                near = rest[(far < self.merge_sigma**2 / 8) & (weights[rest] > 0)]
                group += near.tolist()
                left = [k for k in left if k not in set(near.tolist())]
            groups.append(group)
        m, p, w = [], [], []
        for g in groups:
            v = weights[g] / weights[g].sum()
            at = means[g[0]]
            if len(g) > 1:
                hit = [k for k in g if kind[k]]
                count["merges with a match child"] += bool(hit)
                count["of these, the null child's pose is kept"] += bool(hit) and not kind[g[0]]
                if hit and not kind[g[0]]:
                    count["metres of correction dropped"] += float(np.hypot(*(means[hit[0]] - at)[:2]))
                if pose == "mean":
                    at = at + v @ residual(means[g], at)
                if pose == "match" and hit:
                    at = means[hit[0]]
            d = residual(means[g], at)
            m.append(at)
            p.append(np.einsum("k,kij->ij", v, covs[g]) + np.einsum("k,ki,kj->ij", v, d, d))
            w.append(weights[g].sum())
        w = np.array(w)
        o = np.argsort(-w, kind="stable")
        o = o[(w[o] >= self.prune) | (np.arange(len(o)) == 0)]
        capped = float(w[o[self.max_branches:]].sum())
        o = o[:self.max_branches]
        total = w[o].sum()
        return np.array(m)[o], np.array(p)[o], w[o] / total, float(w.sum() - total), capped
    return types.MethodType(reduce, rule)


class Watched:
    def __init__(self, rule):
        self.rule, self.beliefs = rule, []

    def reset(self):
        self.rule.reset()

    def update(self, prior, measurement, context):
        self.rule.parents = len(prior.weights)
        out = self.rule.update(prior, measurement, context)
        self.beliefs.append((out.posterior.means.copy(), out.posterior.covs.copy(), out.posterior.weights / out.posterior.weights.sum()))
        return out


def run(job):
    mode, root, condition, seed, variant = job
    d = Path(root) / condition / "hypotheses" / f"seed_{seed}"
    if not d.exists():
        d = Path(root) / condition / "mixture_null" / f"seed_{seed}"
    config = json.loads((d / "status.json").read_text())["config"]
    cor = "ci" if mode == "online" else "none"
    assert config["mode"] == mode and config["fusion"]["correlation"] == cor
    base = {"gate": 0.99, "correlation": cor, "area": 10000}
    settings = {"name": "F2", **base}
    if variant == "f1":
        settings = {"name": "F1", "max_null": 0.5, **base}
    if variant == "nomerge":
        settings["merge_sigma"] = 0.0
    if variant.startswith("one"):
        settings["max_branches"] = 1
    if variant.endswith("look0"):
        settings["look_length"] = 0.0
    log = adapters.load_log(d / "log.npz")
    rule = build("fusion", settings)
    count = dict.fromkeys(("merges with a match child", "of these, the null child's pose is kept", "metres of correction dropped"), 0)
    if variant in ("lead", "mean", "match"):
        rule._reduce = reducer(rule, variant, count)
    watched = Watched(rule)
    model = calibration.fit(config["appearance"], Path(root) / "calibration" / f"{condition}.npz")
    memory = build("memory", config["memory"])
    submaps = oracle.fill(memory, oracle.load_map(d / "oracle_map.npz")) if mode == "prior_map" else {}
    plugins = loop.Plugins(*(adapters.make_proprio(config["proprio"], log) for _ in range(2)), memory,
                           build("decoder", config["decoder"], appearance_model=model), watched)
    steps, keep = [], loop._best
    loop._best = own if variant == "own" else keep
    try:
        loop.estimate(log, plugins, loop.LoopSettings(**config["loop"], write=mode == "online", submaps=submaps),
                      lambda **s: steps.append((s["estimate"], s["cov"])))
    finally:
        loop._best = keep
    x, P = np.array([s[0] for s in steps]), np.array([s[1] for s in steps])
    out = dict(seed=seed, variant=variant, count=count)
    logged = d.parent.parent / ("mixture_null" if variant == "f1" else "hypotheses") / d.name / "telemetry.jsonl"
    if variant in ("same", "lead", "f1") and logged.exists():
        tele = [json.loads(line) for line in logged.open()]
        out["gap"] = [float(np.abs(x - np.array([s["estimate"] for s in tele])).max()), float(np.abs(P - np.array([s["cov"] for s in tele])).max())]

    with np.load(d / "truth.npz") as f:
        true = f["poses"][log.obs_index]
    dr = Path(root) / condition / "dead_reckoning" / d.name / "telemetry.jsonl"
    s = [json.loads(line) for line in dr.open()]
    sets = {"reported": (x, P), "dead reckoning": (np.array([a["estimate"] for a in s]), np.array([a["cov"] for a in s]))}
    sets["heaviest alone"] = tuple(np.array(v) for v in zip(*((m[w.argmax()], c[w.argmax()]) for m, c, w in watched.beliefs)))
    for name, (at, cov) in sets.items():
        e = residual(at, true) if at.ndim == 1 else np.array([residual(a, b) for a, b in zip(at, true)])
        nees = np.einsum("ni,ni->n", e, np.linalg.solve(cov, e[..., None])[..., 0])[10:]
        q = cov[:, :2, :2]
        n2 = np.einsum("ni,ni->n", e[:, :2], np.linalg.solve(q, e[:, :2, None])[..., 0])
        score = -0.5 * (n2 + np.linalg.slogdet(q)[1]) - np.log(2 * np.pi)
        out[name] = dict(rms=float(np.sqrt(np.mean(e[:, 0]**2 + e[:, 1]**2))), cover=[float(np.mean(nees <= chi2.ppf(v, 3))) for v in LEVELS], nees=float(nees.mean() / 3),
                         sd=float(np.median(np.sqrt(np.trace(q, axis1=1, axis2=2)))), score=float(score[10:].mean()))
    rng, rank, dens = np.random.default_rng(0), [], []
    for i in range(10, len(true), 10):
        m, c, w = watched.beliefs[i]
        inv, det = np.linalg.inv(c), np.linalg.slogdet(c)[1]
        k = rng.choice(len(w), 400, p=w)
        z = m[k] + np.einsum("nij,nj->ni", np.linalg.cholesky(c)[k], rng.standard_normal((400, 3)))
        z = np.vstack([true[i], z])
        off = z[:, None] - m[None]
        off[..., 2] = (off[..., 2] + np.pi) % (2 * np.pi) - np.pi
        f = np.exp(-0.5 * np.einsum("nmi,mij,nmj->nm", off, inv, off) - 0.5 * det) @ w
        rank.append(np.mean(f[1:] > f[0]))
        c2, o2 = c[:, :2, :2], off[0, :, :2]
        dens.append(np.log(max(np.sum(w * np.exp(-0.5 * np.einsum("mi,mi->m", o2, np.linalg.solve(c2, o2[..., None])[..., 0])) / np.sqrt(np.linalg.det(c2))), 1e-300) / (2 * np.pi)))
    out["mixture"] = dict(cover=[float(np.mean(np.array(rank) <= v)) for v in LEVELS], score=float(np.mean(dens)))
    out["branches"] = [float(np.mean([len(w) for *_, w in watched.beliefs])), float(np.mean([w.max() for *_, w in watched.beliefs]))]
    return out


if __name__ == "__main__":
    mode, root, condition, first, variants = sys.argv[1:6]
    first, variants = int(first), variants.split(",")
    assert first in (1000, 1100, 1200)
    assert first != 1200 or set(variants) <= {"same", "f1", "lead"}, "the last gate's seeds are not for trying variants"
    if "f1" in variants and first == 1000:
        print("(the first gate's log is the plain F1, max_null 1, so f1 is not expected to match it)")
    with Pool(int(os.environ.get("PROCESSES", "1"))) as pool:
        got = pool.map(run, [(mode, root, condition, s, v) for v in variants for s in range(first, first + 20)], 1)
    print(f"\n{mode} {condition}, seeds {first}-{first + 19}")
    show = lambda v: "/".join(f"{x:3.0%}" for x in v)  # noqa: E731
    for v in variants:
        r = [o for o in got if o["variant"] == v]
        mean = lambda a, b: np.mean([o[a][b] for o in r], axis=0)  # noqa: E731, B023
        rms, dr = (np.array([o[k]["rms"] for o in r]) for k in ("reported", "dead reckoning"))
        print(f"  {v:8s} median {np.median(rms):5.2f}  worst {rms.max():5.1f}  fails {(rms > dr).sum():2d} | branches {np.mean([o['branches'][0] for o in r]):4.1f}, weight of heaviest {np.mean([o['branches'][1] for o in r]):.2f}"
              + (f" | largest gap to the log: pose {max(o['gap'][0] for o in r):.1e}, covariance {max(o['gap'][1] for o in r):.1e}" if "gap" in r[0] else ""))
        for name in ("reported", "heaviest alone", "mixture") + (("dead reckoning",) if v == variants[0] else ()):
            line = f"      {name:15s} inside 50/80/95%: {show(mean(name, 'cover'))}, worst seed {min(o[name]['cover'][2] for o in r):4.0%}; log density {mean(name, 'score'):7.2f}, worst seed {min(o[name]['score'] for o in r):7.2f}"
            print(line + ("" if name == "mixture" else f"; NEES/3 {mean(name, 'nees'):5.2f}; median position sd {np.median([o[name]['sd'] for o in r]):5.2f} m"))
        if r[0]["count"]["merges with a match child"]:
            a, b, c = (sum(o["count"][k] for o in r) for k in r[0]["count"])
            print(f"      merges with a match child {a}, null child's pose kept in {b / a:.0%}, mean correction dropped {c / max(b, 1):.2f} m")
