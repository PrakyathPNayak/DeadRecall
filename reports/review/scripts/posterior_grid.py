"""D3 + F1 against brute-force integration on a 2D grid. No code shared with src/ on the exact side.

    uv run python reports/review/scripts/posterior_grid.py

Model, as documented in decoders.py: the robot is at place j with soft membership
h_j(x) = exp(-|x - m_j|^2 / (2 s^2)); a place it stands on is recognisable with probability
1 - null_prior; everything else is "none of these", with appearance ratio 1. Hence

    P(place j | data)  prop.  (1 - null_prior) * L_j * Int p(x) h_j(x) dx
    P(null | data)     prop.  1 - (1 - null_prior) * Sum_j Int p(x) h_j(x) dx
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from deadrecall.contracts import Belief, Candidates, StepContext
from deadrecall.registry import build

S = 1.5


class Fixed:
    """Appearance model that hands back a chosen likelihood ratio (similarity is log10 L / 10)."""
    def fit(self, a, b): return self
    def log_ratio(self, s): return np.asarray(s) * 10 * np.log(10)


def cand(xy, ratio, n):
    k = len(xy)
    sim = np.log10(np.asarray(ratio, float)) / 10
    return Candidates(np.arange(k), sim, sim, np.c_[xy, np.zeros(k)], np.zeros((k, 3, 3)),
                      np.zeros(k, int), np.zeros(k), n)


def code(xy, ratio, std, pi0, mode="occupancy", n=None, merge=3.0):
    xy = np.asarray(xy, float)
    c = cand(xy, ratio, n or len(xy))
    d = build("decoder", {"name": "D3", "null_prior": pi0, "place_prior": mode, "sigma_place": S,
                          "merge_radius": merge}, appearance_model=Fixed())
    f = build("fusion", {"name": "F1", "correlation": "none", "gate": 1.0})
    b = Belief.single(np.zeros(3), np.diag([std**2, std**2, 0.01]))
    ctx = StepContext(0.0, c, 0, {}, np.zeros(3), np.eye(3))
    r = f.update(b, d.decode(c, b), ctx)
    return r.responsibilities, r.null_weight


def exact(places, ratio, std, pi0, cells=1200):
    half = 6 * std + 12
    g = np.linspace(-half, half, cells)
    X, Y = np.meshgrid(g, g)
    da = (g[1] - g[0])**2
    p = np.exp(-(X**2 + Y**2) / (2 * std**2)) / (2 * np.pi * std**2) * da
    mass = np.array([(p * np.exp(-((X - a)**2 + (Y - b)**2) / (2 * S**2))).sum()
                     for a, b in places])
    w = (1 - pi0) * mass * np.asarray(ratio)
    null = 1 - (1 - pi0) * mass.sum()
    return w / (w.sum() + null), null / (w.sum() + null)


if __name__ == "__main__":
    print("1. One place under the prior mean. Null weight: exact / code, and the error in odds")
    print("   std   L     pi0   exact   code   null odds too high by")
    for pi0 in (0.1, 0.01, 0.3):
        for std in (0.3, 1.0, 3.0, 10.0):
            for L in (1, 8, 35, 1000):
                _, e = exact([(0, 0)], [L], std, pi0)
                _, c = code([(0, 0)], [L], std, pi0)
                print(f"  {std:4.1f} {L:5d}  {pi0:5.2f}  {e:6.3f} {c:6.3f}   x{c/(1-c)/(e/(1-e)):.2f}")
    print("\n2. Uninformative appearance (every ratio 1): posterior must equal prior")
    r, n = code([(0, 0)], [1], 0.3, 0.1)
    e, en = exact([(0, 0)], [1], 0.3, 0.1)
    print(f"  place: exact {e[0]:.3f}, code {r[0]:.3f}")
    print("\n3. 'entry' mode, one place holding all N = m entries, every ratio 1")
    for m in (1, 4, 10):
        d = build("decoder", {"name": "D3", "place_prior": "entry"}, appearance_model=Fixed())
        c = cand(np.random.default_rng(0).normal(0, 0.3, (m, 2)), [1.0] * m, m)
        b = d.decode(c, Belief.single(np.zeros(3), np.eye(3)))
        print(f"  N = m = {m:2d}: place gets {b.weights.sum():.3f}, should be 0.900")
