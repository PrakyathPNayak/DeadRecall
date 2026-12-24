"""``kde_ratio``: how much more likely is this cosine if the two looks show the same place?

The densities are Gaussian kernel estimates on a fine grid over [-1, 1], reflected at both ends
because similarities pile up at 1. Three choices matter:

* **One bandwidth for both classes**, set by the narrower class. Under perceptual aliasing the
  "different" sample has a small second mode shaped like the "same" sample. Smoothing both alike
  makes the bias cancel there, which is where every hard decision is made.
* **One pseudo-count from the other class.** The ratio then stays within
  ``[1 / (n_same + 1), n_different + 1]``: n samples cannot support stronger evidence than that.
  Pairs that share a look are not independent, so the honest limit may be lower than this.
* **Isotonic regression**, weighted by the "different" density. It is the closest non-decreasing
  ratio and keeps ``E[ratio | different] = 1``, which a running maximum would not.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import isotonic_regression

from deadrecall.registry import register

MIN_SAMPLES = 10
TINY = 1e-12


def _sample(x: np.ndarray, what: str) -> np.ndarray:
    x = np.asarray(x, float).ravel()
    if len(x) < MIN_SAMPLES:
        raise ValueError(f"need at least {MIN_SAMPLES} {what!r} similarities, got {len(x)}")
    if not np.isfinite(x).all() or np.abs(x).max() > 1 + 1e-3:
        raise ValueError(f"{what!r} similarities must be finite cosines")
    return np.clip(x, -1.0, 1.0)


def _silverman(x: np.ndarray) -> float:
    iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349
    scales = [s for s in (float(np.std(x)), float(iqr)) if s > 0]
    return 0.9 * min(scales, default=0.0) * len(x) ** -0.2


@register("appearance", "kde_ratio")
class KdeRatio:
    def __init__(self, bandwidth: float | None = None, bins: int = 4000) -> None:
        if bandwidth is not None and not bandwidth > 0:
            raise ValueError("bandwidth must be positive")
        self.bandwidth = bandwidth
        self.bins = int(bins)
        self._grid: np.ndarray | None = None
        self._log_ratio: np.ndarray | None = None

    def fit(self, same: np.ndarray, different: np.ndarray) -> KdeRatio:
        same, different = _sample(same, "same"), _sample(different, "different")
        edges = np.linspace(-1.0, 1.0, self.bins + 1)
        width = edges[1] - edges[0]
        h = self.bandwidth or min(_silverman(same), _silverman(different))
        h = max(h, width)

        def mass(x):
            counts = np.histogram(x, edges)[0].astype(float)
            return gaussian_filter1d(counts, h / width, mode="reflect", truncate=6) / len(x)

        s, d = mass(same), mass(different)
        ns, nd = len(same), len(different)
        s_mix = (ns * s + d) / (ns + 1) + TINY
        d_mix = (nd * d + s) / (nd + 1) + TINY
        ratio = isotonic_regression(s_mix / d_mix, weights=d_mix).x
        self._grid = 0.5 * (edges[1:] + edges[:-1])
        self._log_ratio = np.log(ratio)
        return self

    def log_ratio(self, similarity: np.ndarray) -> np.ndarray:
        if self._grid is None:
            raise RuntimeError("kde_ratio has not been fitted")
        x = np.asarray(similarity, float)
        if np.isnan(x).any():
            raise ValueError("similarity is NaN")
        return np.interp(x, self._grid, self._log_ratio)
