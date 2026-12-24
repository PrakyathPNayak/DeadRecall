"""E1 and E2 after the fix in 9d0941d: D3 + F1 against exact posteriors over EVERY map entry.

    uv run python reports/review/scripts/posterior_after_fix.py [k]       # one process, about 1 to 2 minutes

For each query the claim is the responsibility of the best place. The exact side groups entries by true
place, gives each its best member's ratio, and never cuts to the top k. It uses the same assumptions:
  occupancy  P(j) prop. 0.9 * E[h_j(x)] * L_j,  null = 1 - 0.9 * Sum_j E[h_j(x)],  x ~ N(mu, s^2 I), where
             h_j = exp(-|x - m_j|^2 / (2 s_place^2)), divided by its sum where that exceeds 1: places are
             2 m apart on this road, so the raw bumps overlap and would count the same ground twice
  entry      P(j) prop. 0.9 * n_j / N * N(m_j; mu, S) * L_j,  null = 0.1 / area
"over" is the share of queries where the claim exceeds the exact value by more than 0.1, "under" the
reverse. Seeds: 4900-4903 fit the ratio, 4000-4003 are scored. The prior is honest: N(truth, s^2 I).
"""
import os
import sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from deadrecall.contracts import Belief, Candidates, StepContext
from deadrecall.registry import build
from posterior_calibration import fit

K = int(sys.argv[1]) if len(sys.argv) > 1 else 10
VAR, AREA, STDS = 1.5**2, 1e4, (0.5, 1.0, 3.0, 5.0, 10.0)
HALF = np.random.default_rng(5).normal(size=(500, 2))
DRAWS = np.concatenate([HALF, -HALF])
print(f"k = {K}\nalias map       sd  prior      | mean claim  exact |  over  under | claims > 0.5: share, mean, right")
for alias, novel in ((4, 0.1), (10, 0.1), (40, 0.3)):
    model, out = fit(alias, novel), []
    fuse = build("fusion", {"name": "F1", "correlation": "none"})
    dec = {m: build("decoder", {"name": "D3", "place_prior": m}, appearance_model=model) for m in ("occupancy", "entry")}
    for seed in range(4000, 4004):
        log, tr = build("world", {"name": "fig8", "laps": 2, "alias": alias, "novel": novel}).generate(seed)
        xy, app = tr.poses[log.obs_index, :2], log.appearance.astype(float)
        n, rng = len(xy) // 2, np.random.default_rng(seed)
        for part in (0, 1):
            for q in rng.choice(np.arange(200, n), 60, replace=False):
                ids = n + np.flatnonzero(~tr.obs_novel[n:]) if part == 0 else np.arange(q - 40)
                sim = np.clip(app[ids] @ app[q], -1, 1)
                lr, place = model.log_ratio(sim), tr.obs_place[ids]
                there = np.unique(place)
                centre = np.array([xy[ids[place == p]].mean(0) for p in there])
                L = np.exp([lr[place == p].max() for p in there])
                share = np.array([(place == p).mean() for p in there])
                top = np.argsort(-sim)[:K]
                c = Candidates(ids[top], sim[top], sim[top], np.c_[xy[ids[top]], np.zeros(K)],
                               np.tile(1e-4 * np.eye(3), (K, 1, 1)), np.zeros(K, int), np.zeros(K), len(ids))
                for s in STDS:
                    mu = xy[q] + s * rng.normal(size=2)
                    b = Belief.single([*mu, 0], np.diag([s * s, s * s, 0.01]))
                    t = s * s + VAR
                    dens = np.exp(-((centre - mu) ** 2).sum(1) / (2 * t)) / (2 * np.pi * t)
                    x = mu + s * DRAWS
                    h = np.exp(-(x**2).sum(1)[:, None] / (2 * VAR) + x @ centre.T / VAR - (centre**2).sum(1) / (2 * VAR))
                    a = 0.9 * (h / np.maximum(h.sum(1, keepdims=True), 1)).mean(0)
                    exact = {"occupancy": (a * L, 1 - a.sum()), "entry": (0.9 * share * dens * L, 0.1 / AREA)}
                    for e, (m, d) in enumerate(dec.items()):
                        z = d.decode(c, b)
                        r = fuse.update(b, z, StepContext(0.0, c, 0, {}, np.zeros(3), np.eye(3))).responsibilities
                        j = int(np.argmax(r))
                        w, null = exact[m]
                        same = np.hypot(*(centre - z.means[j, :2]).T) <= 2.0
                        out.append((part, s, e, r[j], w[same].sum() / (w.sum() + null),
                                    np.hypot(*(z.means[j, :2] - xy[q])) <= 3))
    out = np.array(out, float)
    for part in (0, 1):
        for s in STDS:
            for e in (0, 1):
                x = out[(out[:, 0] == part) & (out[:, 1] == s) & (out[:, 2] == e)]
                g, y = x[:, 3] - x[:, 4], x[x[:, 3] > 0.5]
                tail = f"{len(y) / len(x):6.1%}  {y[:, 3].mean():.2f}  {y[:, 5].mean():.2f}" if len(y) else "  0.0%"
                print(f"x{alias:<4} {['complete', 'partial '][part]} {s:4.1f}  {['occupancy', 'entry    '][e]}  |"
                      f"   {x[:, 3].mean():.3f}    {x[:, 4].mean():.3f} | {(g > 0.1).mean():5.1%}  {(g < -0.1).mean():5.1%} | {tail}", flush=True)
