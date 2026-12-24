"""The D3 + F1 chain written again from its documentation, replayed on the gate's logs, then ablated.

    PROCESSES=3 uv run python reports/review/scripts/gate_replay.py <online runs> <condition> <variant,...> [seeds]
    With FRESH=4100 the worlds are generated from that seed on, instead of read from the runs.

Own code: odometry, retrieval, merging, null odds, gating, intersection, moment matching, writing.
Shared with src/: only the fitted appearance ratio. Variants:
  same       the gate's main row: occupancy prior, k = 10, covariance intersection
  step       as same, but every step starts from the logged pose, covariance and memory, so that rounding
             cannot build up; prints the largest one-step difference
  nudge      as same, with 1e-9 m added to the pose at the first query; shows how fast rounding grows
  oracle     wrong candidates (over 3 m from the robot, by truth) are removed before decoding
  only_ci    as same, but the spread of the component means is left out of the heading variance
  no_pump    as same, but no update may raise the heading variance above the prior's
  no_heading updates never touch heading or its variance; position only
  sure       a step is used only if null has less than half the responsibility
  sure_pump  sure and no_pump together
  thin       only every 4th observation may correct, about one per 2 m place; all are still stored
  sure_oracle, sure_step    the second gate's F1 with oracle, and its one-step check
  sure_true  the second gate's F1, but an update led by a wrong candidate is skipped, by truth
  gated      top-1 with the gate (D0 and F0); gated_step is its one-step check
  gated_true the same, skipping the update when the best candidate is wrong, by truth
  none       fixes treated as independent; none_sure is the same with sure
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize_scalar
from deadrecall.registry import build

GATE, PLACE, AREA, NULL = 9.21034037197618, 1.5**2, 1e4, 0.1
TWO_PI = 2 * np.pi


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


def move(x, P, t, v, w, dt, q):
    """wheel_gyro, from its docstring, one sample at a time."""
    for ti, vi, wi in zip(t, v, w, strict=True):
        mid = x[2] + wi * dt / 2
        c, s, ds = np.cos(mid), np.sin(mid), vi * dt
        t0 = max(ti - dt, 0.0)
        bias, cross = q["sigma_bias"] ** 2 * ti, 0.5 * q["sigma_bias"] ** 2 * t0 * ti
        r = min(cross, np.sqrt(bias * P[2, 2])) / P[2, 2]
        F = np.array([[1, 0, -ds * s], [0, 1, ds * c], [0, 0, 1.0]])
        Q = np.array([-ds * s / 2, ds * c / 2, 1.0])
        P = F @ P @ F.T
        # correlation of the pose with the bias, before this sample's rotation is applied
        g = r * dt * P[:, 2]
        along = q["sigma_v"] ** 2 * dt + q["sigma_scale"] ** 2 * 50 * abs(vi) * dt
        u = np.array([c, s, 0.0])
        P = P + np.outer(Q, g) + np.outer(g, Q) + (q["sigma_omega"] ** 2 * dt + bias * dt**2) * np.outer(Q, Q) + along * np.outer(u, u)
        x = np.array([x[0] + ds * c, x[1] + ds * s, x[2] + wi * dt])
    return np.array([x[0], x[1], wrap(x[2])]), (P + P.T) / 2


def softmean(lr, pos):
    w = np.exp(lr - lr.max())
    return w @ pos / w.sum()


def intersect(x, P, z, R):
    """Fused estimate with the weight that minimises log det, by a numerical search."""
    if np.trace(P[:2, :2] @ np.linalg.inv(R)) <= 3:
        return None
    Pi, Ri = np.linalg.inv(P), np.zeros((3, 3))
    Ri[:2, :2] = np.linalg.inv(R)
    a = np.linalg.eigvals(np.linalg.solve(R, P[:2, :2])).real
    f = lambda w: -(np.log(w) + np.sum(np.log(w + (1 - w) * a)))  # noqa: E731
    w = minimize_scalar(f, bounds=(1e-6, 1), method="bounded", options={"xatol": 1e-10}).x
    C = np.linalg.inv(w * Pi + (1 - w) * Ri)
    step = (1 - w) * C[:, :2] @ np.linalg.inv(R) @ (z - x[:2])
    return step, C


def world(d, condition, seed):
    if seed < 2000:
        with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
            log = {k: f[k] for k in f.files}
            return log, g["poses"][log["obs_index"]], json.loads(str(log["meta"]))
    alias, novel = int(condition[5:7]), int(condition[-2:]) / 100
    a, b = build("world", {"name": "fig8", "laps": 3, "alias": alias, "novel": novel}).generate(seed)
    log = {k: getattr(a, k) for k in ("t", "v", "omega", "obs_index", "appearance")}
    return log, b.poses[a.obs_index], {"nominal": a.nominal, "dt": a.dt}


def run(job):
    root, condition, variant, seed = job
    d = Path(root) / condition / ("top1_gated" if "gated" in variant else "mixture_null") / f"seed_{seed}"
    with np.load(Path(root) / "calibration" / f"{condition}.npz") as f:
        model = build("appearance", "kde_ratio").fit(f["same"], f["different"])
    log, true, meta = world(d, condition, seed)
    q, dt, idx, look = meta["nominal"], meta["dt"], log["obs_index"], log["appearance"].astype(float)
    n = len(idx)
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    look = look.astype(np.float32)
    when = log["t"][idx]
    x, P, done = np.zeros(3), 1e-9 * np.eye(3), 0
    X, C = np.zeros((n, 3)), np.zeros((n, 3, 3))
    if "step" in variant:
        saved = [json.loads(s) for s in (d / "telemetry.jsonl").open()]
        one = np.zeros((n, 3))
    pump = 0.0  # heading variance that updates really added, after any change the variant makes
    for i in range(n):
        cut = slice(done, idx[i] + 1)
        x, P = move(x, P, log["t"][cut], log["v"][cut], log["omega"][cut], dt, q)
        done = idx[i] + 1
        m = int(np.searchsorted(when, when[i] - 20.0, side="right"))
        if m:
            sim = look[:m] @ look[i]
            top = np.lexsort((np.arange(m), -sim))[:10]
            if "oracle" in variant:
                top = top[np.hypot(*(true[top, :2] - true[i, :2]).T) <= 3]
        if "gated" in variant:
            if m and not (variant == "gated_true" and np.hypot(*(true[top[0], :2] - true[i, :2])) > 3):
                z, R = X[top[0], :2], C[top[0]][:2, :2] + PLACE * np.eye(2)
                e = z - x[:2]
                out = intersect(x, P, z, R) if e @ np.linalg.solve(P[:2, :2] + R, e) <= GATE else None
                if out:
                    x, P = x + out[0], (out[1] + out[1].T) / 2
                    x[2] = wrap(x[2])
        elif m and len(top) and not (variant == "thin" and i % 4) and variant != "odometry":
            cos = np.clip(look[top].astype(float) @ look[i].astype(float), -1, 1)
            lr = model.log_ratio(cos)
            pos, cov = X[top, :2], C[top][:, :2, :2] + PLACE * np.eye(2)
            groups = []
            for j in np.argsort(-lr, kind="stable"):
                for g in groups:
                    if np.hypot(*(pos[j] - pos[g[0]])) <= 3:
                        g.append(j)
                        break
                else:
                    groups.append([j])
            known = 0.9 * TWO_PI * PLACE / AREA
            parts, null = [], (1 - known * len(groups)) / AREA
            for g in groups:
                w = np.exp(lr[g] - lr[g].max())
                w /= w.sum()
                z = w @ pos[g]
                R = np.einsum("j,jab->ab", w, cov[g]) + np.einsum("j,ja,jb->ab", w, pos[g] - z, pos[g] - z)
                S, e = P[:2, :2] + R, z - x[:2]
                far = e @ np.linalg.solve(S, e)
                if far <= GATE:
                    parts.append((known * np.exp(lr[g[0]] - far / 2) / (TWO_PI * np.sqrt(np.linalg.det(S))), z, R))
            total = null + sum(p[0] for p in parts)
            use = parts and not (("sure" in variant) and null / total > 0.5)
            if use and variant == "sure_true":
                b, z, _ = max(parts, key=lambda a: a[0])
                lead = next(g[0] for g in groups if np.allclose(z, softmean(lr[g], pos[g])))
                use = np.hypot(*(true[top[lead], :2] - true[i, :2])) <= 3
            if use:
                mean, second, first = np.zeros(3), null / total * P, []
                for b, z, R in parts:
                    if variant.startswith("none"):
                        K = P[:, :2] @ np.linalg.inv(P[:2, :2] + R)
                        out = K @ (z - x[:2]), P - K @ P[:2]
                    else:
                        out = intersect(x, P, z, R) or (np.zeros(3), P)
                    out[0][2] = wrap(out[0][2])  # src keeps headings wrapped; matters once their sd passes 1 rad
                    first.append((b / total, out[0]))
                    mean += b / total * out[0]
                    second = second + b / total * out[1]
                spread = sum(b * np.outer(s, s) for b, s in first) - np.outer(mean, mean)
                new = second + spread
                if variant == "only_ci":
                    new = second + spread * np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]])
                if variant == "no_heading":
                    mean[2] = 0
                    new[2, :], new[:, 2] = 0, 0
                    new[2, 2] = P[2, 2]
                if "pump" in variant and new[2, 2] > P[2, 2]:
                    k = np.array([1, 1, np.sqrt(P[2, 2] / new[2, 2])])
                    new = new * np.outer(k, k)
                pump += new[2, 2] - P[2, 2]
                x, P = x + mean, (new + new.T) / 2
                x[2] = wrap(x[2])
        if variant == "nudge" and i == 0:
            x = x + np.array([1e-9, 0, 0])
        if "step" in variant:
            a, b = np.array(saved[i]["estimate"]), np.array(saved[i]["cov"])
            one[i] = np.hypot(*(x - a)[:2]), abs(wrap(x[2] - a[2])), np.abs(P - b).max() / np.abs(b).max()
            x, P = a, b
        X[i], C[i] = x, P
    err = np.hypot(*(X - true)[:, :2].T)
    e = X - true
    e[:, 2] = wrap(e[:, 2])
    nees = np.einsum("ia,ia->i", e, np.linalg.solve(C, e[..., None])[..., 0])
    out = dict(seed=seed, rms=float(np.sqrt(np.mean(err**2))), pump=float(pump), cover=float(np.mean(nees[10:] <= 7.814727903251179)), sd=float(np.sqrt(C[-1][2, 2])),
               sd_pos=float(np.median(np.sqrt(np.trace(C[:, :2, :2], axis1=1, axis2=2)))))
    if "step" in variant:
        out["one"] = one.max(0).tolist()
    if variant in ("same", "nudge") and seed < 2000:
        logged = np.array([json.loads(s)["estimate"] for s in (d / "telemetry.jsonl").open()])
        gap = np.hypot(*(X - logged)[:, :2].T)
        out["gap"] = [float(gap[:n // 3].max()), float(gap.max()), float(np.sqrt(np.mean(np.sum((logged - true)[:, :2] ** 2, 1))))]
    return variant, out


if __name__ == "__main__":
    root, condition, variants = sys.argv[1:4]
    start = int(os.environ.get("FRESH", "1000"))
    assert not 2000 <= start < 2040, "held-out seeds"
    seeds = range(start, start + int(sys.argv[4]) if len(sys.argv) > 4 else start + 20)
    with Pool(int(os.environ.get("PROCESSES", "1"))) as pool:
        got = pool.map(run, [(root, condition, v, s) for v in variants.split(",") for s in seeds], 1)
    base = {o["seed"]: o["rms"] for o in map(lambda s: run((root, condition, "odometry", s))[1], seeds)}
    print(f"{condition}, {len(seeds)} seeds. dead reckoning median {np.median(list(base.values())):.1f} m")
    for v in variants.split(","):
        r = [o for name, o in got if name == v]
        x = np.array([o["rms"] for o in r])
        print(f"  {v:10s} median {np.median(x):6.1f}  worst {x.max():6.1f}  worse than dead reckoning {np.mean([o['rms'] > base[o['seed']] for o in r]):4.0%}"
              f" | heading sd at the end, median {np.median([o['sd'] for o in r]):6.2f} rad | heading variance added by updates, median {np.median([o['pump'] for o in r]):+7.3f}"
              f" | inside the 95% region, mean {np.mean([o['cover'] for o in r]):4.0%} | position sd {np.median([o['sd_pos'] for o in r]):6.1f} m")
        if os.environ.get("BY_SEED"):
            print("     coverage by seed: " + " ".join(f"{o['seed'] % 1000}:{o['cover']:.0%}" for o in r))
            print("     rms by seed:      " + " ".join(f"{o['seed'] % 1000}:{o['rms']:.1f}" for o in r))
        if "step" in v:
            print("     largest one-step difference over all steps and seeds: position %.1e m, heading %.1e rad, covariance %.1e relative"
                  % tuple(np.max([o["one"] for o in r], axis=0)))
        if v in ("same", "nudge") and start < 2000:
            for o in r:
                print(f"     seed {o['seed']}: replay rms {o['rms']:7.2f}, logged {o['gap'][2]:7.2f}; largest gap on lap 1 {o['gap'][0]:.1e} m, ever {o['gap'][1]:.1e} m")
