"""Evidence a place gets when its leader is the best of m looks. Fair evidence averages 1 on wrong places.

    uv run python reports/review/scripts/leader_ratio.py
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from deadrecall.registry import build

for alias, novel in ((1, 0.0), (10, 0.1), (40, 0.3)):
    same, diff, best = [], [], {1: [], 4: [], 12: []}
    for seed in range(4900, 4903):
        log, tr = build("world", {"name": "fig8", "laps": 3, "alias": alias, "novel": novel}).generate(seed)
        a, p, rng = log.appearance.astype(float), tr.obs_place, np.random.default_rng(seed)
        ok = np.flatnonzero(~tr.obs_novel)
        i, j = rng.choice(ok, (2, 300_000))
        cos, d = np.einsum("ij,ij->i", a[i], a[j]), i != j
        same.append(cos[d & (p[i] == p[j])])
        diff.append(cos[p[i] != p[j]])
        rows = [np.flatnonzero((p == q) & ~tr.obs_novel) for q in range(320)]
        for q in rng.choice(ok, 400, replace=False):
            for place in rng.integers(0, 320, 60):
                if place != p[q] and len(rows[place]) >= 4:
                    s = a[rows[place]] @ a[q]
                    for m in best:
                        best[m].append(s[:m].max())
    model = build("appearance", "kde_ratio").fit(np.concatenate(same), np.concatenate(diff))
    print(f"x{alias}: mean ratio on a wrong place, best of 1, 4, up to 12 looks:",
          *(f"{np.exp(model.log_ratio(np.array(best[m]))).mean():.2f}" for m in best),
          f"| ratio at a typical true match {np.exp(model.log_ratio(np.median(np.concatenate(same)))):.0f}")
