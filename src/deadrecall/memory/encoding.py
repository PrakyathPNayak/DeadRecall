"""Random Fourier position codes (PROJECT.md section 3.1). Pure functions; no key uses them yet.

    W rows ~ N(0, I / l^2)                       l is a length in metres, never the map size
    phi(x) = [cos(Wx), sin(Wx)] / sqrt(m)        unit norm, 2m numbers
    phi(x) . phi(y) ~ k = exp(-|x - y|^2 / (2 l^2))

Kernel noise. Over draws of W the estimate is unbiased with standard deviation exactly
``(1 - k^2) / sqrt(2m)``. The far-field floor is therefore ``1 / sqrt(2m)``, which is one over the
root of the *stored* dimension, and a factor sqrt(2) below the ``1 / sqrt(m)`` in the spec. W is
frozen, so for one run this is a fixed error per displacement and does not average out over time.

Rigid motions. ``phi(x + d)`` is ``phi(x)`` with frequency j rotated by ``w_j . d``. A rotation R of
the point is not a phase shift: ``phi_W(R x) = phi_{WR}(x)``, so it needs other frequencies.
"""

from __future__ import annotations

import numpy as np


def frequencies(m: int, length_scale: float, seed: int, dim: int = 2) -> np.ndarray:
    """(m, dim) read-only frequency matrix W, in radians per metre."""
    if m < 1 or not (np.isfinite(length_scale) and length_scale > 0):
        raise ValueError("need m >= 1 and a positive length scale in metres")
    w = np.random.default_rng(seed).standard_normal((m, dim)) / length_scale
    w.setflags(write=False)
    return w


def encode(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """phi(x): positions (..., dim) to unit-norm codes (..., 2m), all cosines first."""
    phase = np.asarray(x, float) @ w.T
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=-1) / np.sqrt(len(w))


def encode_uncertain(mean: np.ndarray, cov: np.ndarray, w: np.ndarray) -> np.ndarray:
    """E[phi(x)] for x ~ N(mean, cov). The norm is below 1 on purpose: do not re-normalise."""
    variance = np.einsum("ma,...ab,mb->...m", w, np.asarray(cov, float), w)
    fade = np.exp(-0.5 * variance)
    return encode(mean, w) * np.concatenate([fade, fade], axis=-1)


def translate(code: np.ndarray, shift: np.ndarray, w: np.ndarray) -> np.ndarray:
    """phi(x + shift) from phi(x), without knowing x: one 2D rotation per frequency."""
    phase = np.asarray(shift, float) @ w.T
    c, s = np.cos(phase), np.sin(phase)
    cos, sin = np.split(np.asarray(code, float), 2, axis=-1)
    return np.concatenate([cos * c - sin * s, sin * c + cos * s], axis=-1)
