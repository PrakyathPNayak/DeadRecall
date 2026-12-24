"""Worst stretch for wheel_gyro over all start points of lap 2, and coverage in a filter with fixes.

    uv run python reports/review/scripts/world_scan.py            # seeds 4000-4399, own integrator
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2
from deadrecall.registry import build

runs = [build("world", {"name": "fig8", "obs_every": 5000, "dim": 2}).generate(s) for s in range(4000, 4400)]
log, path = runs[0][0], runs[0][1].poses
V, W = np.stack([a.v for a, _ in runs], 1), np.stack([a.omega for a, _ in runs], 1)
S, dt, n, q95 = V.shape[1], log.dt, len(log.t), chi2.ppf(0.95, 3)
model = build("proprio", {"name": "wheel_gyro", "nominal": log.nominal})
before = np.vstack([np.zeros(3), path])


def errors(start, stops):
    """Vectorised arcs. (K, S, 3)"""
    a, ds = W[start:stops[-1]] * dt, V[start:stops[-1]] * dt
    h = before[start, 2] + np.cumsum(a, 0) - a / 2
    c = ds * np.sinc(a / (2 * np.pi))
    k = np.array(stops) - start - 1
    e = np.stack([before[start, 0] + np.cumsum(c * np.cos(h), 0)[k], before[start, 1] + np.cumsum(c * np.sin(h), 0)[k],
                  h[k] + a[k] / 2], -1) - path[np.array(stops) - 1][:, None]
    e[..., 2] = np.arctan2(np.sin(e[..., 2]), np.cos(e[..., 2]))
    return e


def nees(e, P):
    return np.einsum("...i,...i->...", e, np.linalg.solve(P, e[..., None])[..., 0])


lap, rows = n // 3, []
lengths = [100, 500, 1000, 1500, 2000, 2500, 3000, 4000]
for start in range(lap, 2 * lap, lap // 40):
    stops = [start + m for m in lengths]
    _, P = model.propagate(np.tile(before[start], (S, 1)), np.zeros((S, 3, 3)), log.t[start:stops[-1]],
                           V[start:stops[-1]], W[start:stops[-1]], dt, np.array(lengths) - 1)
    v = nees(errors(start, stops), P)
    rows.append(np.stack([v.mean(1), (v > q95).mean(1)], -1))
r = np.array(rows)
print("NEES mean over 400 seeds (sd 0.12), 40 start points around lap 2")
for i, m in enumerate(lengths):
    print(f"  {m / 10:4.0f} m: median start {np.median(r[:, i, 0]):.2f}, range {r[:, i, 0].min():.2f} to {r[:, i, 0].max():.2f};"
          f" beyond the 95% bound: worst start {r[:, i, 1].max():.1%}; starts above 3.9: {(r[:, i, 0] > 3.9).mean():.0%}")
for every, sigma in ((200, 1.5), (1000, 1.5), (2500, 1.5)):
    rng, mean, cov, out = np.random.default_rng(4000), np.zeros((S, 3)), np.zeros((S, 3, 3)), []
    for a in range(0, n - every + 1, every):
        b = a + every
        m, P = model.propagate(mean, cov, log.t[a:b], V[a:b], W[a:b], dt)
        mean, cov = m[0], P[0]
        e = mean - path[b - 1]
        e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
        out.append(nees(e, cov))
        G = cov[:, :, :2] @ np.linalg.inv(cov[:, :2, :2] + sigma**2 * np.eye(2))
        z = path[b - 1, :2] + sigma * rng.normal(size=(S, 2))
        mean = mean + np.einsum("sij,sj->si", G, z - mean[:, :2])
        cov = cov - G @ cov[:, :2]
        cov = (cov + cov.transpose(0, 2, 1)) / 2
    o = np.array(out)
    print(f"filter, independent fix every {every / 10:.0f} m: mean NEES {o.mean():.2f}, worst time {o.mean(1).max():.2f}, "
          f"beyond 95%: {(o > q95).mean():.1%} (ideal 5%), worst time {(o > q95).mean(1).max():.1%}")
