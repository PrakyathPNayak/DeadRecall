"""Small Gaussian helpers shared by decoders and fusion rules."""

from __future__ import annotations

import numpy as np

from deadrecall.contracts import wrap_angle


def symmetric(a: np.ndarray) -> np.ndarray:
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a - b`` with the heading, if there is one (third column), wrapped."""
    d = np.array(np.asarray(a, float) - b)
    if d.shape[-1] == 3:
        d[..., 2] = wrap_angle(d[..., 2])
    return d


def moment_match(
    means: np.ndarray, covs: np.ndarray, weights: np.ndarray, origin: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of a mixture, including the spread of the component means.

    ``weights`` sum to 1. Headings are averaged as offsets from ``origin``, so components on either
    side of pi do not cancel. The covariance is never divided by the number of components.
    """
    d = residual(means, origin)
    shift = weights @ d
    spread = d - shift
    cov = np.einsum("h,hij->ij", weights, covs) + np.einsum("h,hi,hj->ij", weights, spread, spread)
    mean = origin + shift
    if len(mean) == 3:
        mean[2] = wrap_angle(mean[2])
    return mean, symmetric(cov)
