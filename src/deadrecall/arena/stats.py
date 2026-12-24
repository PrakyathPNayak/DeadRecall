"""Statistics over paired seeds. ``inf`` is a legal error (a failed run); NaN never is.

Percentiles are order statistics, so they never interpolate between a number and ``inf``.
Comparisons in which both sides are ``inf`` count as "no difference": neither method is better.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta, binom

RESAMPLES = 10_000


def _checked(values) -> np.ndarray:
    x = np.asarray(values, float)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError("need a non-empty list of values")
    if np.isnan(x).any():
        raise ValueError("NaN is not a result: record a failed run as inf")
    return x


def percentile(values, q: float) -> float:
    """Smallest value with at least ``q`` percent of the sample at or below it."""
    x = np.sort(_checked(values))
    return float(x[max(int(np.ceil(q / 100 * len(x) - 1e-9)), 1) - 1])


def _medians(x: np.ndarray) -> np.ndarray:
    """Median along the last axis. Two infinities average to ``inf``, not NaN."""
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    return 0.5 * (x[..., (n - 1) // 2] + x[..., n // 2])


def median(values) -> float:
    return float(_medians(_checked(values)))


def worst(values, seeds) -> tuple[float, int]:
    x = _checked(values)
    i = int(np.argmax(x))
    return float(x[i]), int(list(seeds)[i])


def _difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    both = np.isinf(a) & np.isinf(b)
    with np.errstate(invalid="ignore"):
        return np.where(both, 0.0, a - b)


def _reduction(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``1 - a / b``: the share of b's error that a removes. Negative if a is worse."""
    both = (np.isinf(a) & np.isinf(b)) | ((a == 0) & (b == 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(both, 0.0, 1.0 - a / b)


COMPARISONS = {"difference": _difference, "reduction": _reduction}


def _resample(n: int, seed: int, resamples: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, (resamples, n))


def _interval(samples: np.ndarray, level: float) -> tuple[float, float]:
    tail = 50 * (1 - level)
    return percentile(samples, tail), percentile(samples, 100 - tail)


def median_interval(
    values, level: float = 0.95, seed: int = 0, resamples: int = RESAMPLES
) -> tuple[float, float]:
    x = _checked(values)
    return _interval(_medians(x[_resample(len(x), seed, resamples)]), level)


def paired_bootstrap(
    a,
    b,
    compare: str = "difference",
    level: float = 0.95,
    seed: int = 0,
    resamples: int = RESAMPLES,
) -> tuple[float, float, float]:
    """Compare the medians of two methods run on the same seeds: (value, low, high).

    Seeds are resampled jointly, so the luck of a hard seed is shared by both methods.
    """
    a, b = _checked(a), _checked(b)
    if len(a) != len(b):
        raise ValueError(f"paired samples must match: {len(a)} against {len(b)}")
    f = COMPARISONS[compare]
    rows = _resample(len(a), seed, resamples)
    low, high = _interval(f(_medians(a[rows]), _medians(b[rows])), level)
    return float(f(_medians(a), _medians(b))), low, high


def exact_median_interval(values, level: float = 0.95) -> tuple[float, float]:
    """Order-statistic interval for a median: at least ``level`` coverage for any distribution.

    For 20 values it runs from the 6th to the 15th. Below 6 values no such interval exists at 95%,
    and the answer is the whole line. A bootstrap of the median is slightly too narrow at n = 20.
    """
    x = np.sort(_checked(values))
    n, tail = len(x), (1 - level) / 2
    j = int(np.sum(binom.cdf(np.arange(n // 2 + 1), n, 0.5) <= tail))
    return (float(x[j - 1]), float(x[n - j])) if j else (-np.inf, np.inf)


def paired_difference(a, b, level: float = 0.95) -> tuple[float, float, float]:
    """Median over seeds of ``a - b`` on the same seed: (value, low, high).

    This is not the difference of the medians: it says what changes on a typical seed. The interval
    is exact, not a bootstrap.
    """
    a, b = _checked(a), _checked(b)
    if len(a) != len(b):
        raise ValueError(f"paired samples must match: {len(a)} against {len(b)}")
    d = _difference(a, b)

    def middle(x):
        with np.errstate(invalid="ignore"):
            return np.nan_to_num(_medians(x), nan=0.0, posinf=np.inf, neginf=-np.inf)

    return float(middle(d)), *exact_median_interval(d, level)


def rate_interval(count: int, total: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval. A bootstrap of 0 failures in 20 would claim [0, 0]."""
    if total <= 0 or not 0 <= count <= total:
        raise ValueError(f"bad count {count} of {total}")
    tail = (1 - level) / 2
    low = 0.0 if count == 0 else beta.ppf(tail, count, total - count + 1)
    high = 1.0 if count == total else beta.ppf(1 - tail, count + 1, total - count)
    return float(low), float(high)
