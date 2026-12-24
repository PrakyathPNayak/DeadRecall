"""Covariance intersection and F1 against independent numerics.

    uv run python reports/review/scripts/ci_and_ekf.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize_scalar
from deadrecall.contracts import Belief, Candidates, StepContext
from deadrecall.estimation.ekf import ci_omega
from deadrecall.registry import build


def spd(rng, n, lo=-2, hi=2):
    q = np.linalg.qr(rng.normal(size=(n, n)))[0]
    return (q * 10 ** rng.uniform(lo, hi, n)) @ q.T


def ctx():
    e = np.zeros(0)
    return StepContext(0.0, Candidates(e, e, e, np.zeros((0, 3)), np.zeros((0, 3, 3)), e, e), 0, {},
                       np.zeros(3), np.eye(3))


rng = np.random.default_rng(4000)
worst = 0.0
wrong_threshold = 0
for _ in range(2000):
    d = rng.choice([2, 3])
    P, R = spd(rng, 3), spd(rng, d)
    H = np.eye(3)[:d]

    def cost(w):  # -log det of the information matrix, written from the definition
        return -np.linalg.slogdet(w * np.linalg.inv(P) + (1 - w) * H.T @ np.linalg.inv(R) @ H)[1]

    grid = np.linspace(1e-6, 1, 2001)
    w0 = grid[np.argmin([cost(w) for w in grid])] if _ < 200 else None
    best = minimize_scalar(cost, bounds=(1e-6, 1), method="bounded", options={"xatol": 1e-10})
    low = min(best.fun, cost(1.0), cost(1e-6), cost(w0) if w0 else np.inf)
    worst = max(worst, cost(ci_omega(P, R)) - low)
    if d == 2:
        wrong_threshold += (ci_omega(P, R) == 1.0) != (np.trace(P[:2, :2] @ np.linalg.inv(R)) <= 3)
print(f"CI: excess log det over a numerical minimum, worst of 2000: {worst:.1e}; "
      f"trace > 3 rule broken {wrong_threshold} times")

# CI consistency for the worst case of any joint covariance with these marginals.
bad = 0.0
for _ in range(3000):
    P, R = spd(rng, 3, -1, 1), spd(rng, 2, -1, 1)
    LP, LR = np.linalg.cholesky(P), np.linalg.cholesky(R)
    u, _s, vt = np.linalg.svd(rng.normal(size=(3, 2)), full_matrices=False)
    C = LP @ (u * rng.uniform(0.9, 1, 2)) @ vt @ LR.T  # correlations up to 1
    w = ci_omega(P, R)
    if w == 1.0:
        continue
    Pw, Rw = P / w, R / (1 - w)
    K = Pw[:, :2] @ np.linalg.inv(Pw[:2, :2] + Rw)
    A = np.eye(3)
    A[:, :2] -= K
    claimed = A @ Pw
    actual = A @ P @ A.T + K @ R @ K.T + A @ C @ K.T + K @ C.T @ A.T
    bad = max(bad, -np.linalg.eigvalsh(claimed - actual).min() / np.trace(claimed))
print(f"CI: largest amount by which the true covariance exceeds the claimed one: {bad:.1e} (0 is ideal)")

# F1 with correlation none against importance sampling of the exact mixture posterior in 3D.
err_w, err_m, err_c = [], [], []
for trial in range(20):
    # Heading sd is kept small: a spread of radians wraps, which no Gaussian filter represents.
    scale = np.diag([1, 1, 0.1])
    P = scale @ spd(rng, 3, -1, 0.7) @ scale
    h = 3
    Z, Rs = rng.normal(0, 3, (h, 2)), np.array([spd(rng, 2, -0.5, 0.7) for _ in range(h)])
    w = rng.dirichlet(np.ones(h + 1))
    area = 50.0
    x = rng.multivariate_normal(np.zeros(3), P, 400_000)
    like = np.stack([w[j] * np.exp(-0.5 * np.einsum("ni,ij,nj->n", x[:, :2] - Z[j], np.linalg.inv(Rs[j]),
                     x[:, :2] - Z[j])) / (2 * np.pi * np.sqrt(np.linalg.det(Rs[j]))) for j in range(h)])
    like = np.vstack([like, np.full(len(x), w[h] / area)])
    tot = like.sum(0)
    post = like.mean(1) / like.mean(1).sum()
    m = (tot[:, None] * x).sum(0) / tot.sum()
    c = np.einsum("n,ni,nj->ij", tot, x - m, x - m) / tot.sum()
    r = build("fusion", {"name": "F1", "correlation": "none", "gate": 1.0, "area": area}).update(
        Belief.single(np.zeros(3), P), Belief(Z, Rs, w[:h], w[h]), ctx())
    err_w.append(abs(np.append([], r.null_weight - post[h])))
    err_m.append(np.abs((r.posterior.means[0] - m) / np.sqrt(np.diag(c))).max())
    err_c.append(np.abs(r.posterior.covs[0] - c).max() / np.trace(c))
print(f"F1 'none' against 400k samples, 20 random mixtures: null weight off by at most "
      f"{np.max(err_w):.4f}, mean by {np.max(err_m):.3f} sd, covariance by {np.max(err_c):.3f} of trace")
