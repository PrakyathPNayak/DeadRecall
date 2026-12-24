"""Pilot B, written again without src/ or experiments/pilot_b.py. Vectorised NumPy.

    uv run python reports/review/scripts/pilot_b_check.py table           # the published table
    uv run python reports/review/scripts/pilot_b_check.py regimes         # where does K3 win?
    uv run python reports/review/scripts/pilot_b_check.py tuned0          # equal tuning; 0-4 pick the world
    uv run python reports/review/scripts/pilot_b_check.py road            # the project's own fig8
    uv run python reports/review/scripts/pilot_b_check.py why             # shortlist or Fourier code?

Seeds: 4100-4104 for tables, 4200-4202 to tune, 4300-4309 to report tuned settings.
"""
import os
import sys
from multiprocessing import Pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

K, RADIUS = 10, 3.0


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def square(seed, places=6000, group=300, side=400.0, distinct=0.35, noise=0.0485, queries=300,
           written_std=0.0, dim=64, **_):
    """Returns true map xy, stored xy, stored descriptors, place ids, query xy, descriptors, ids."""
    g = np.random.default_rng(seed)
    xy = side * (g.random((places, 2)) - 0.5)
    group_of = np.empty(places, int)
    group_of[g.permutation(places)] = np.arange(places) // group
    base = unit(g.standard_normal((group_of.max() + 1, dim)))[group_of]
    look = unit(base + distinct * unit(g.standard_normal((places, dim))))
    stored = unit(look + noise * g.standard_normal((places, dim)))
    q = g.permutation(places)[:queries]
    seen = unit(look[q] + noise * g.standard_normal((queries, dim)))
    return xy, xy + written_std * g.standard_normal(xy.shape), stored, np.arange(places), xy[q], seen, q


def road(seed, alias=10, novel=0.1, laps=1, queries=300, written_std=0.0, blend=0.0, **_):
    """The project's fig8: a map of whole laps, queries from the lap after them."""
    from deadrecall.registry import build
    log, tr = build("world", {"name": "fig8", "laps": laps + 1, "alias": alias, "novel": novel,
                              "blend": blend}).generate(seed)
    g = np.random.default_rng(seed)
    xy, a, p = tr.poses[log.obs_index, :2], log.appearance.astype(float), tr.obs_place
    n = len(xy) * laps // (laps + 1)
    q = g.choice(n + np.flatnonzero(~tr.obs_novel[n:]), queries, replace=False)
    return xy[:n], xy[:n] + written_std * g.standard_normal((n, 2)), a[:n], p[:n], xy[q], a[q], p[q]


def expected(mu, var, x, scale):
    d2 = ((mu[:, None] - x[None]) ** 2).sum(-1)
    t = scale**2 + var
    return scale**2 / t * np.exp(-d2 / (2 * t))


def fourier(mu, var, x, scale, m, seed=0):
    w = np.random.default_rng([seed, 77]).standard_normal((m, 2)) / scale
    a, b = mu @ w.T, x @ w.T
    fade = np.exp(-0.5 * var * (w**2).sum(1))
    return ((np.cos(a) * fade) @ np.cos(b).T + (np.sin(a) * fade) @ np.sin(b).T) / m


def score(key, cos, mu, var, x, entry_var):
    """Higher is better; -inf is dropped. ``var`` is the reported prior variance per axis.
    With "entry" set, K3 and K4 also use the covariance of the stored positions, as K5 always does."""
    if key[1].get("entry"):
        var = var + entry_var
    name, p = key[0], {"w": 0.5, "l": 5.0, "m": 128, "n": 50, "pad": 1.5, "limit": 9.2103, **key[1]}
    if name == "K0":
        return cos
    if name == "K3":
        return cos + p["w"] * fourier(mu, var, x, p["l"], p["m"])
    if name == "K5":
        d2 = ((mu[:, None] - x[None]) ** 2).sum(-1)
        return np.where(d2 / (var + entry_var + p["pad"] ** 2) <= p["limit"], cos, -np.inf)
    if name == "KF":  # K4 expected with the whole map as shortlist
        return cos + p["w"] * expected(mu, var, x, p["l"])
    cut = np.partition(cos, -min(p["n"], cos.shape[1]), axis=1)[:, -min(p["n"], cos.shape[1])][:, None]
    s = -((mu[:, None] - x[None]) ** 2).sum(-1) if name == "K4n" else cos + p["w"] * expected(mu, var, x, p["l"])
    return np.where(cos >= cut, s, -np.inf)


def evaluate(make, args, seed, keys, drifts, ratio=1.0):
    """{(key label, drift): (recall@1, recall@10, exact place @1)}"""
    xy, stored, look, ids, truth, seen, target = make(seed, **args)
    cos = seen @ look.T
    noise = np.random.default_rng(seed + 10**6).standard_normal(truth.shape)
    near = ((truth[:, None] - xy[None]) ** 2).sum(-1) <= RADIUS**2
    out = {}
    if make is square:
        rank = (cos > cos[np.arange(len(target)), target][:, None]).sum(1)
        out["miss"] = np.mean(rank >= 50)
    else:
        cut = np.partition(cos, -50, axis=1)[:, -50][:, None]
        out["miss"] = 1 - np.mean((near & (cos >= cut)).any(1))
    for d in drifts:
        var = (ratio * d + 1e-3) ** 2
        for label, key in keys.items():
            s = score(key, cos, truth + d * noise, var, stored, args.get("written_std", 0) ** 2)
            top = np.argpartition(-s, K - 1, axis=1)[:, :K]
            vals = np.take_along_axis(s, top, 1)
            top = np.take_along_axis(top, np.argsort(-vals, axis=1), 1)
            ok = np.take_along_axis(s, top, 1) > -np.inf
            hit = np.take_along_axis(near, top, 1) & ok
            same = (ids[top[:, 0]] == target) & ok[:, 0]
            out[label, d] = hit[:, 0].mean(), hit.any(1).mean(), same.mean()
    return out


def _call(a):
    return evaluate(*a)


def table(pool, make, args, keys, drifts, seeds, ratio=1.0):
    r = pool.map(_call, [(make, args, s, keys, drifts, ratio) for s in seeds], 1)
    return {k: np.array([x[k] for x in r]) for k in r[0]}


KEYS = {"K0": ("K0", {}), "K3": ("K3", {}), "K4 nearest": ("K4n", {}), "K4 expected": ("K4e", {}),
        "K5": ("K5", {}), "full map, expected": ("KF", {})}


def show(r, keys, drifts, metric):
    for label in keys:
        cells = (f"{r[label, d][:, metric].mean():.2f} ±{1.96 * r[label, d][:, metric].std(ddof=1) / len(r[label, d])**.5:.2f}" for d in drifts)
        print(f"  {label:20s}", *cells, sep="  ")


def margins(r, drifts):
    """K3 minus rival, paired by seed. A star marks a 95% t interval above 0."""
    from scipy.stats import t
    out = []
    for metric in (1, 0):
        for rival in ("K4 expected", "K5"):
            for d in drifts:
                x = r["K3", d][:, metric] - r[rival, d][:, metric]
                half = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / len(x) ** 0.5
                out.append(f"{x.mean():+.2f}{'*' if x.mean() - half > 0 else ' '}")
    return out


def main(what):
    with Pool(int(os.environ.get("PROCESSES", "1"))) as pool:
        if what == "table":
            drifts = (0, 5, 10, 20, 40)
            for ratio in (1.0, 0.25):
                r = table(pool, square, {}, KEYS, drifts, range(4100, 4105), ratio)
                for m, name in enumerate(("recall@1", "recall@10", "exact place @1")):
                    print(f"{name}, reported / true sd {ratio}, drift {drifts}")
                    show(r, KEYS, drifts, m)
            print(f"true place outside the top 50 by appearance: {r['miss'].mean():.1%}")
        if what in ("regimes", "road"):
            drifts = (5, 10, 20, 40)
            if what == "regimes":
                make, cases = square, [
                    {}, {"noise": 0.07}, {"noise": 0.1}, {"noise": 0.15}, {"group": 1000}, {"group": 3000},
                    {"group": 6000}, {"side": 200.0}, {"side": 200.0, "noise": 0.1}, {"side": 1200.0},
                    {"distinct": 0.2}, {"distinct": 0.0}, {"written_std": 5.0}, {"written_std": 10.0}]
            else:
                make, cases = road, [
                    {"alias": a, "laps": n, "novel": v, "written_std": w}
                    for a, v in ((1, 0.0), (4, 0.1), (10, 0.1), (40, 0.3)) for n in (1, 3) for w in (0.0, 5.0)]
            print("K3 minus rival, paired; * = 95% interval above zero. drifts 5 10 20 40 m\n"
                  "case | miss50 | r@10 vs K4e | r@10 vs K5 | r@1 vs K4e | r@1 vs K5 | K3 r@10 | K3 r@1")
            for c in cases:
                r = table(pool, make, c, KEYS, drifts, range(4100, 4105))
                m = margins(r, drifts)
                k3 = [" ".join(f"{r['K3', d][:, i].mean():.2f}" for d in drifts) for i in (1, 0)]
                print(" ".join(f"{k}={v}" for k, v in c.items()) or "default", f"{r['miss'].mean():.2f}",
                      *(" ".join(m[i:i + 4]) for i in range(0, 16, 4)), *k3, sep=" | ", flush=True)
        if what == "why":
            drifts = (5, 10, 20, 40)
            keys = {"K3": ("K3", {}), "K3, m = 1024": ("K3", {"m": 1024}), "K4 expected, n = 50": ("K4e", {}),
                    "K4 expected, n = 200": ("K4e", {"n": 200}), "K4 expected, n = 800": ("K4e", {"n": 800}),
                    "closed form, all": ("KF", {}), "K5": ("K5", {})}
            for make, c in ((road, {"alias": 40, "novel": 0.3, "laps": 3}), (square, {"noise": 0.1})):
                r = table(pool, make, c, keys, drifts, range(4100, 4105))
                for m in (1, 0):
                    print(f"{make.__name__} {c} recall@{[1, 10][m]}, drift {drifts}")
                    show(r, keys, drifts, m)
            keys = {"K3": ("K3", {}), "K3 + entry covariance": ("K3", {"entry": 1}), "K4 expected": ("K4e", {}),
                    "K4 expected + entry": ("K4e", {"entry": 1}), "K5": ("K5", {})}
            for w in (5.0, 10.0):
                r = table(pool, square, {"written_std": w}, keys, drifts, range(4100, 4105))
                print(f"stored positions off by {w} m per axis, recall@1, drift {drifts}")
                show(r, keys, drifts, 0)
        if what.startswith("tuned"):
            tuned(pool, CASES[int(what[5:])])


WL = [{"w": w, "l": l} for w in (0.2, 0.5, 1, 2) for l in (5, 10, 20, 40)]
GRIDS = {  # 16 settings each; K3 and both K4s share one grid of weights and length scales
    "K3": [("K3", p) for p in WL],
    "K4 expected, n=50": [("K4e", {"n": 50, **p}) for p in WL],
    "K4 expected, n=300": [("K4e", {"n": 300, **p}) for p in WL],
    "K5": [("K5", {"limit": g, "pad": q}) for g in (2.773, 4.605, 9.21, 13.82) for q in (0.5, 1.5, 3, 5)]}
CASES = [(square, {}), (square, {"noise": 0.1}), (square, {"distinct": 0.0}),
         (road, {"alias": 10, "novel": 0.1, "laps": 3}), (road, {"alias": 40, "novel": 0.3, "laps": 3})]


def tuned(pool, case):
    """Best setting by mean recall over the four drifts on 4200-4202, scored on 4300-4309."""
    from scipy.stats import t
    make, c = case
    drifts, seeds = (5, 10, 20, 40), range(4300, 4310)
    flat = {(k, i): key for k, g in GRIDS.items() for i, key in enumerate(g)}
    r = table(pool, make, c, flat, drifts, range(4200, 4203))
    for m, name in ((0, "recall@1"), (1, "recall@10")):
        best = {k: max(range(16), key=lambda i, k=k: np.mean([r[(k, i), d][:, m] for d in drifts])) for k in GRIDS}
        chosen = {k: GRIDS[k][i] for k, i in best.items()}
        x = table(pool, make, c, chosen, drifts, seeds)
        print(f"{make.__name__} {c} {name}, drift {drifts} m")
        for k in GRIDS:
            line = " ".join(f"{x[k, d][:, m].mean():.3f}" for d in drifts)
            if k != "K3":
                cells = []
                for d in drifts:
                    g = x["K3", d][:, m] - x[k, d][:, m]
                    h = t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / len(g) ** 0.5
                    cells.append(f"{g.mean():+.3f}±{h:.3f}{'*' if g.mean() - h > 0 else '-' if g.mean() + h < 0 else ' '}")
                line += "  K3 minus it: " + " ".join(cells)
            print(f"  {k:19s} {line}  {chosen[k][1]}")


if __name__ == "__main__":
    main(sys.argv[1])
