"""Is "80% sure" right 80% of the time? D3 + F1 on fig8 logs with an honest prior.

    uv run python reports/review/scripts/posterior_calibration.py [k] [aliases]     # 10 takes 80 s; '50 10' 60 s

The prior mean is drawn from N(truth, s^2 I), so any miscalibration comes from D3, F1, the ratio or
the top-k cut. Map entries sit at their true positions (correlation "none").
  complete  the map is a full separate lap, as in prior_map mode; queries come from another lap
  partial   the map is the current lap up to 20 s ago: the robot stands on unmapped road
  prior "full"  is not in src/: Bayes over ALL entries, P(i) prop. N(m_i; mu, S) * ratio_i, normalised over
            the map, null = 0.1. It shows what the same ratios allow if the map is known to be complete.
Seeds: 4900-4903 fit the ratio, 4000-4003 are scored. A claim is right if the leader is within 3 m.
"""
import os
import sys
from multiprocessing import Pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from deadrecall.contracts import Belief, Candidates, StepContext
from deadrecall.registry import build

K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
WORLDS = {1: 0.0, 4: 0.1, 10: 0.1, 40: 0.3}
if len(sys.argv) > 2:
    WORLDS = {a: WORLDS[a] for a in map(int, sys.argv[2].split(','))}


def fit(alias, novel):
    same, diff, rng = [], [], np.random.default_rng(1)
    for seed in range(4900, 4904):
        log, tr = build("world", {"name": "fig8", "laps": 2, "alias": alias, "novel": novel}).generate(seed)
        a, xy, t = log.appearance.astype(float), tr.poses[log.obs_index, :2], log.t[log.obs_index]
        i, j = rng.integers(0, len(t), (2, 200_000))
        ok = abs(t[i] - t[j]) > 20
        far = np.hypot(*(xy[i] - xy[j]).T) > 3
        cos = np.einsum("ij,ij->i", a[i], a[j])
        diff.append(cos[ok & far])
        p = tr.obs_place
        same.append(cos[ok & (p[i] == p[j]) & ~tr.obs_novel[i] & ~tr.obs_novel[j]])
    return build("appearance", "kde_ratio").fit(np.concatenate(same), np.concatenate(diff))


def job(a):
    alias, novel = a
    model, out = fit(alias, novel), []
    fuse = build("fusion", {"name": "F1", "correlation": "none"})
    dec = {m: build("decoder", {"name": "D3", "place_prior": m}, appearance_model=model)
           for m in ("occupancy", "entry")}
    for seed in range(4000, 4004):
        log, tr = build("world", {"name": "fig8", "laps": 2, "alias": alias, "novel": novel}).generate(seed)
        xy, app = tr.poses[log.obs_index, :2], log.appearance.astype(float)
        n, rng = len(xy) // 2, np.random.default_rng(seed)
        for part in ("complete", "partial"):
            for q in rng.choice(np.arange(200, n), 60 if K > 10 else 120, replace=False):
                ids = np.arange(n, 2 * n) if part == "complete" else np.arange(q - 40)
                if part == "complete":
                    ids = ids[~tr.obs_novel[ids]]
                sim = np.clip(app[ids] @ app[q], -1, 1)
                top = np.argsort(-sim)[:K]
                c = Candidates(ids[top], sim[top], sim[top], np.c_[xy[ids[top]], np.zeros(K)],
                               np.zeros((K, 3, 3)) + 1e-4 * np.eye(3), np.zeros(K, int), np.zeros(K), len(ids))
                lr_all = model.log_ratio(sim)
                for s in (1.0, 3.0, 10.0):
                    b = Belief.single([*(xy[q] + s * rng.normal(size=2)), 0], np.diag([s * s, s * s, .01]))
                    e = xy[ids] - b.means[0, :2]
                    w = np.exp(-(e**2).sum(1) / (2 * (s * s + 2.25)))
                    w = 0.9 * w / max(w.sum(), 1e-300) * np.exp(lr_all)
                    w = w / (w.sum() + 0.1)
                    j = np.argmax(w)
                    claim = w[np.hypot(*(xy[ids] - xy[ids[j]]).T) <= 3].sum()
                    out.append((alias, part == "partial", s, 2, w.sum(), 0, claim,
                                np.hypot(*(xy[ids[j]] - xy[q])) <= 3))
                    for m, d in dec.items():
                        meas = d.decode(c, b)
                        r = fuse.update(b, meas, StepContext(0., c, 0, {}, np.zeros(3), np.eye(3)))
                        right = np.hypot(*(meas.means[:, :2] - xy[q]).T) <= 3
                        out.append((alias, part == "partial", s, m == "entry", r.responsibilities.sum(),
                                    r.responsibilities[right].sum(), r.responsibilities.max(initial=0),
                                    right[np.argmax(r.responsibilities)] if r.responsibilities.any() else 0))
    return np.array(out, float)


if __name__ == "__main__":
    with Pool(int(os.environ.get("PROCESSES", "1"))) as p:
        r = np.concatenate(p.map(job, WORLDS.items(), 1))
    print(f"k = {K}. claimed = mean of the best responsibility when it is above 0.5; right = how often it was")
    print("alias map       std  prior       share>0.5  claimed  right | wrong and >0.9 sure")
    for alias in WORLDS:
        for part in (0, 1):
            for s in (1, 3, 10):
                for e in (0, 1, 2):
                    x = r[(r[:, 0] == alias) & (r[:, 1] == part) & (r[:, 2] == s) & (r[:, 3] == e)]
                    y = x[x[:, 6] > 0.5]
                    bad = np.mean((x[:, 6] > 0.9) & (x[:, 7] == 0))
                    c, g = (y[:, 6].mean(), y[:, 7].mean()) if len(y) else (np.nan, np.nan)
                    print(f"x{alias:<4} {['complete', 'partial '][part]} {s:4d}  {['occupancy', 'entry    ', 'full     '][e]}"
                          f"   {len(y) / len(x):6.1%}    {c:5.3f}   {g:5.3f} | {bad:.1%}")
