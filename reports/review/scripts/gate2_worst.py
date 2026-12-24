"""How a lost seed got lost: one line per 60 s. Which places were on offer, and what was trusted.

    uv run python reports/review/scripts/gate2_worst.py <online runs> <condition> <seed>
"""
import json
import sys
from pathlib import Path
import numpy as np

d = Path(sys.argv[1]) / sys.argv[2] / "mixture_null" / f"seed_{sys.argv[3]}"
with np.load(d / "log.npz") as f, np.load(d / "truth.npz") as g:
    true, t = g["poses"][f["obs_index"]], f["t"][f["obs_index"]]
s = [json.loads(x) for x in (d / "telemetry.jsonl").open()]
x, P = np.array([a["estimate"] for a in s]), np.array([a["cov"] for a in s])
e = x - true
e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2]))
nees = np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])
print(f"{sys.argv[2]} seed {sys.argv[3]}\n  from s | error m, heading error rad, NEES at the end | position sd | right place on offer, kept by F1 | trusted right, wrong")
n = 120
for a in range(0, len(s), n):
    offer = kept = right = wrong = 0
    for i in range(a, min(a + n, len(s))):
        ids = np.array((s[i]["candidates"] or {"ids": []})["ids"], int)
        if not len(ids):
            continue
        r = np.array(s[i]["responsibilities"] or np.zeros(len(ids)))
        ok = np.hypot(*(true[ids, :2] - true[i, :2]).T) <= 3
        offer += ok.any()
        kept += (ok & (r > 0)).any()
        if s[i]["accepted"]:
            right += ok[r.argmax()]
            wrong += not ok[r.argmax()]
    k = min(a + n, len(s)) - 1
    print(f"  {t[a]:6.0f} | {np.hypot(*e[k, :2]):5.1f}  {e[k, 2]:+.3f}  {nees[k]:6.1f} | {np.sqrt(np.trace(P[k, :2, :2])):5.1f} | {offer:3d} {kept:3d} | {right:3d} {wrong:3d}")
