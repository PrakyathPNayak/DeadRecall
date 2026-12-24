"""The online D3 + F2 chain written again from its documentation, run on the gate's logs.

    PROCESSES=3 uv run python reports/review/scripts/gate3_rewrite.py <online runs> <condition,...>

Own code: odometry, retrieval, merging of candidates, null odds, branching, look length, intersection, merging
and pruning of branches, reporting and writing. Shared with src/: the fitted appearance ratio only.
Truth is read for the error alone.
"""
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from gate_replay import AREA, GATE, NULL, PLACE, TWO_PI, intersect, move, wrap  # noqa: E402, F401
from deadrecall.registry import build  # noqa: E402

LOOK, CLOSE, PRUNE, CAP = 3.0, 0.5**2 / 8, 1e-4, 30


def places(model, look, i, m, X, C):
    """D3 with the occupancy prior: merged places (position, covariance, evidence) and the null density."""
    top = np.lexsort((np.arange(m), -(look[:m] @ look[i])))[:10]
    lr = model.log_ratio(np.clip(look[top].astype(float) @ look[i].astype(float), -1, 1))
    pos, cov, groups = X[top, :2], C[top][:, :2, :2] + PLACE * np.eye(2), []
    for j in np.argsort(-lr, kind="stable"):
        home = next((g for g in groups if np.hypot(*(pos[j] - pos[g[0]])) <= 3), None)
        if home is None:
            groups.append([j])
        else:
            home.append(j)
    known, out = 0.9 * TWO_PI * PLACE / AREA, []
    for g in groups:
        w = np.exp(lr[g] - lr[g].max())
        w /= w.sum()
        z = w @ pos[g]
        out.append((z, sum(a * (cov[k] + np.outer(pos[k] - z, pos[k] - z)) for a, k in zip(w, g)), known * np.exp(lr[g[0]])))
    return out, (1 - known * len(groups)) / AREA


def branch(tree, found, null, a):
    """tree: list of [weight, pose, covariance]. ``a`` is the share of a look that this step is worth."""
    grown, seen = [], False
    tables = []
    for w, x, P in tree:
        row = []
        for z, R, e in found:
            S, d = P[:2, :2] + R, z - x[:2]
            far = d @ np.linalg.solve(S, d)
            row.append(e * np.exp(-far / 2) / (TWO_PI * np.sqrt(np.linalg.det(S))) if far <= GATE else 0.0)
        tables.append(row)
        seen |= any(row)
    if not seen:
        return tree
    for (w, x, P), row in zip(tree, tables):
        E = sum(row) / null
        stay = w
        children = []
        for (z, R, _), b in zip(found, row):
            if b:
                gain = w * ((1 + E) ** a - 1) * b / sum(row)
                fused = intersect(x, P, z, R)
                children.append((gain, fused, x, P))
        grown.append((stay, children, x, P))
    total = sum(s + sum(c[0] for c in ch) for s, ch, *_ in grown)
    parents, born = [], []
    for stay, children, x, P in grown:
        stay /= total
        for gain, fused, *_ in children:
            gain /= total
            if gain <= PRUNE:
                continue
            if fused is None:
                stay += gain
            else:
                y = x + fused[0]
                y[2] = wrap(y[2])
                born.append([gain, y, (fused[1] + fused[1].T) / 2])
        parents.append([stay, x, P])
    pool = sorted(parents + born, key=lambda b: -b[0])
    kept = []
    while pool:
        lead, rest, group = pool[0], [], [pool[0]]
        for b in pool[1:]:
            d = b[1] - lead[1]
            d[2] = wrap(d[2])
            M = (b[2] + lead[2]) / 2
            far = d @ np.linalg.solve(M, d) / 8 + 0.5 * np.log(np.linalg.det(M) / np.sqrt(np.linalg.det(b[2]) * np.linalg.det(lead[2])))
            (group if far < CLOSE else rest).append(b)
        kept.append([sum(b[0] for b in group), lead[1], spread(group, lead[1])])
        pool = rest
    kept.sort(key=lambda b: -b[0])
    kept = [b for k, b in enumerate(kept) if k == 0 or b[0] >= PRUNE][:CAP]
    total = sum(b[0] for b in kept)
    return [[w / total, x, P] for w, x, P in kept]


def spread(group, at):
    """Second moment of a set of branches about a pose."""
    total, P = sum(b[0] for b in group), np.zeros((3, 3))
    for w, x, Q in group:
        d = x - at
        d[2] = wrap(d[2])
        P = P + w / total * (Q + np.outer(d, d))
    return (P + P.T) / 2


def run(job):
    root, condition, seed = job
    d = Path(root) / condition / "hypotheses" / f"seed_{seed}"
    with np.load(Path(root) / "calibration" / f"{condition}.npz") as f:
        model = build("appearance", "kde_ratio").fit(f["same"], f["different"])
    with np.load(d / "log.npz") as f:
        log = {k: f[k] for k in f.files}
    meta = json.loads(str(log["meta"]))
    q, dt, idx = meta["nominal"], meta["dt"], log["obs_index"]
    look = log["appearance"].astype(float)
    look = (look / np.linalg.norm(look, axis=1, keepdims=True)).astype(np.float32)
    n, when, done = len(idx), log["t"][idx], 0
    X, C, count = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros(n)
    tree = [[1.0, np.zeros(3), 1e-9 * np.eye(3)]]
    for i in range(n):
        cut = slice(done, idx[i] + 1)
        step = np.zeros(3)
        for v, w in zip(log["v"][cut], log["omega"][cut]):
            step = step + dt * np.array([v * np.cos(step[2] + w * dt / 2), v * np.sin(step[2] + w * dt / 2), w])
        tree = [[w, *move(x, P, log["t"][cut], log["v"][cut], log["omega"][cut], dt, q)] for w, x, P in tree]
        done = idx[i] + 1
        m = int(np.searchsorted(when, when[i] - 20.0, side="right"))
        if m:
            tree = branch(tree, *places(model, look, i, m, X, C), min(1.0, np.hypot(*step[:2]) / LOOK))
        best = max(tree, key=lambda b: b[0])
        X[i], C[i], count[i] = best[1], spread(tree, best[1]) if len(tree) > 1 else best[2], len(tree)
    s = [json.loads(line) for line in (d / "telemetry.jsonl").open()]
    logged, cov = np.array([a["estimate"] for a in s]), np.array([a["cov"] for a in s])
    with np.load(d / "truth.npz") as f:
        true = f["poses"][idx]
    gap = np.hypot(*(X - logged)[:, :2].T)
    rms = lambda a: float(np.sqrt(np.mean(np.sum((a - true)[:, :2] ** 2, 1))))  # noqa: E731
    first = int(np.argmax(gap > 1e-3)) if (gap > 1e-3).any() else n
    return seed, rms(X), rms(logged), float(gap.max()), first, float(np.abs(C - cov)[:first].max()), count.mean()


if __name__ == "__main__":
    root = sys.argv[1]
    for condition in sys.argv[2].split(","):
        with Pool(int(os.environ.get("PROCESSES", "1"))) as pool:
            got = pool.map(run, [(root, condition, s) for s in range(1200, 1220)], 1)
        a, b = (np.array([g[k] for g in got]) for k in (1, 2))
        print(f"\n{condition}: median error, rewrite {np.median(a):.3f}, logged {np.median(b):.3f}; largest difference in a seed's error {np.abs(a - b).max():.1e} m; "
              f"seeds that never differ by 1 mm: {sum(g[4] == 3775 for g in got)} of 20")
        for g in got:
            if g[4] < 3775:
                print(f"   seed {g[0]}: error {g[1]:.2f}, logged {g[2]:.2f}; first differs by 1 mm at step {g[4]}, largest gap {g[3]:.2g} m; covariance until then within {g[5]:.1e}")
