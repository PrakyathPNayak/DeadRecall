"""World noise and NEES on fresh seeds 4000-4399, without exact_covariance or propagate.

    uv run python reports/review/scripts/world_check.py

The reference is a 5-state covariance recursion (x, y, heading, bias, scale) along the true path:
the filter that wheel_gyro approximates. Only the logs, and wheel_gyro's answer, come from src/.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.stats import chi2
from deadrecall.registry import build

SEEDS = range(4000, 4400)
runs = [build("world", {"name": "fig8", "obs_every": 5000, "dim": 2}).generate(s) for s in SEEDS]
log, path = runs[0][0], runs[0][1].poses
V, W = np.stack([a.v for a, _ in runs]), np.stack([a.omega for a, _ in runs])
dt, nom, n = log.dt, log.nominal, len(log.t)
before = np.vstack([np.zeros(3), path[:-1]])
S = len(runs)


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def drive(start, stops):
    """Dead reckoning of every seed from the true pose, by exact arcs. {stop: (S, 3) error}"""
    x = np.tile(before[start], (S, 1))
    out = {}
    for k in range(start, max(stops)):
        a, ds = W[:, k] * dt, V[:, k] * dt
        chord = ds * np.sinc(a / (2 * np.pi))
        x[:, 0] += chord * np.cos(x[:, 2] + a / 2)
        x[:, 1] += chord * np.sin(x[:, 2] + a / 2)
        x[:, 2] += a
        if k + 1 in stops:
            e = x - path[k]
            e[:, 2] = wrap(e[:, 2])
            out[k + 1] = e
    return out


def reference(start, stops):
    P = np.zeros((5, 5))
    P[3, 3] = nom["sigma_bias"] ** 2 * start * dt
    P[4, 4] = nom["sigma_scale"] ** 2
    out = {}
    for k in range(start, max(stops)):
        mid = before[k, 2] + 0.5 * wrap(path[k, 2] - before[k, 2])
        c, s, d = np.cos(mid), np.sin(mid), 1.0 * dt
        P[3, 3] += nom["sigma_bias"] ** 2 * dt
        F = np.eye(5)
        F[0, 2], F[1, 2] = -d * s, d * c
        F[:3, 3] = [-d * s * dt / 2, d * c * dt / 2, dt]
        F[0, 4], F[1, 4] = d * c, d * s
        g = np.array([-d * s * dt / 2, d * c * dt / 2, dt, 0, 0])
        h = np.array([c, s, 0, 0, 0])
        P = F @ P @ F.T + nom["sigma_omega"] ** 2 / dt * np.outer(g, g) + nom["sigma_v"] ** 2 * dt * np.outer(h, h)
        if k + 1 in stops:
            out[k + 1] = P[:3, :3].copy()
    return out


def nees(e, P):
    return np.einsum("...i,...i->...", e, np.linalg.solve(P, e[..., None])[..., 0])


model = build("proprio", {"name": "wheel_gyro", "nominal": nom})
print(f"{S} seeds. NEES mean (ideal 3) and share beyond the 95% / 99% bounds")
print("start  length | reference: mean  >95%  >99% | wheel_gyro: mean  >95%  >99% | position only: mean (ideal 2)  >95% | true/reported position sd")
for start in (0, 944, 4720, 7551, 15103):
    stops = [start + m for m in (100, 300, 500, 1000, 2000, 3000, 6293, 12000, n) if start + m <= n and (start == 0 or m <= 6293)]
    stops = sorted(set(stops))
    errors, ref = drive(start, stops), reference(start, stops)
    first = np.tile(before[start], (S, 1))
    _, cov = model.propagate(first, np.zeros((S, 3, 3)), log.t[start:stops[-1]], V.T[start:stops[-1]],
                             W.T[start:stops[-1]], dt, np.array(stops) - start - 1)
    for i, stop in enumerate(stops):
        e = errors[stop]
        a, b, p = nees(e, ref[stop]), nees(e, cov[i]), nees(e[:, :2], cov[i][:, :2, :2])
        ratio = np.sqrt((e[:, :2] ** 2).sum(1).mean() / np.trace(cov[i][:, :2, :2], axis1=1, axis2=2).mean())
        q3, q2 = chi2.ppf([0.95, 0.99], 3), chi2.ppf(0.95, 2)
        print(f"{start / 10:5.0f} {(stop - start) / 10:6.0f} m | {a.mean():5.2f} {np.mean(a > q3[0]):6.1%} {np.mean(a > q3[1]):6.1%} |"
              f" {b.mean():5.2f} {np.mean(b > q3[0]):6.1%} {np.mean(b > q3[1]):6.1%} | {p.mean():5.2f} {np.mean(p > q2):6.1%} | {ratio:.2f}")
rms = np.sqrt(np.mean([(e[:, :2] ** 2).sum(1) for e in drive(0, list(range(50, n, 50))).values()], axis=0))
print(f"dead reckoning RMS error: median {np.median(rms):.1f} m, 95th percentile {np.percentile(rms, 95):.1f}, worst {rms.max():.1f}")
