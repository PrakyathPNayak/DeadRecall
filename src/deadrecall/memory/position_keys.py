"""Keys that use position: K1-K5. Score convention: cosine + weight * position term.

==== =============================================== =============================================
K1   sinusoid of position / current map extent       expected to fail (Pilot C)
K2   random Fourier code, metric length scale        ``cos + weight * k(mu, x)``
K3   K2, query attenuated by the prior covariance    ``cos + weight * E[k(z, x)]``, z ~ prior
K4   top-n by appearance, then re-rank by position   ``rank`` is "nearest" or "expected"
K5   uncertainty gate, then appearance inside it     1912.12367
==== =============================================== =============================================

What K3 can and cannot gain. For z ~ N(mu, S), with l the length scale,

    E[k(z, x)] = |I + S / l^2|^(-1/2) exp(-(x - mu)^T (S + l^2 I)^-1 (x - mu) / 2)

K3 approximates this with 2m numbers per entry, so ``K4(rank="expected")`` is K3 without the
Fourier noise, restricted to a shortlist. K3 can only win where the true match misses the shortlist.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from deadrecall.contracts import Belief, Candidates, MemoryEntry
from deadrecall.memory.encoding import encode, encode_uncertain, frequencies
from deadrecall.memory.keys import AppearanceKey, Key
from deadrecall.registry import register

EVERYTHING = np.iinfo(np.int64).max


def expected_kernel(x: np.ndarray, mean: np.ndarray, cov: np.ndarray, scale: float) -> np.ndarray:
    """Closed form of E[k(z, x)] above, for positions x (K, 2)."""
    total = cov / scale**2 + np.eye(2)
    d = (x - mean) / scale
    return np.exp(-0.5 * np.einsum("ki,ij,kj->k", d, np.linalg.inv(total), d)) / np.sqrt(
        np.linalg.det(total)
    )


class _JointKey(Key):
    """Stores and searches ``[appearance, sqrt(weight) * position code]``."""

    def __init__(self, weight: float = 0.5) -> None:
        if weight < 0:
            raise ValueError("weight must not be negative")
        self.gain = np.sqrt(weight)

    def _code(self, position: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _query_code(self, prior: Belief) -> np.ndarray:
        return self._code(prior.means[prior.best, :2])

    def encode_entry(self, entry: MemoryEntry, pose: np.ndarray) -> np.ndarray:
        return np.concatenate([entry.appearance, self.gain * self._code(pose[:2])])

    def encode_query(self, appearance: np.ndarray, prior: Belief) -> np.ndarray:
        return np.concatenate([appearance, self.gain * self._query_code(prior)])


@register("key", "K1")
class MapNormalisedKey(_JointKey):
    """Octave sinusoids of position / extent. The extent follows the map, stored codes do not."""

    def __init__(self, weight: float = 0.5, octaves: int = 6) -> None:
        super().__init__(weight)
        self.freq = np.pi * 2.0 ** np.arange(octaves)
        self.extent = 1.0

    def _code(self, position: np.ndarray) -> np.ndarray:
        phase = np.outer(position / self.extent, self.freq).ravel()
        return np.concatenate([np.cos(phase), np.sin(phase)]) / np.sqrt(len(phase))

    def encode_entry(self, entry: MemoryEntry, pose: np.ndarray) -> np.ndarray:
        self.extent = max(self.extent, float(np.abs(pose[:2]).max()))
        return super().encode_entry(entry, pose)


@register("key", "K2")
class MetricKey(_JointKey):
    def __init__(
        self, weight: float = 0.5, length_scale: float = 5.0, m: int = 128, seed: int = 0
    ) -> None:
        super().__init__(weight)
        self.w = frequencies(m, length_scale, seed)

    def _code(self, position: np.ndarray) -> np.ndarray:
        return encode(position, self.w)


@register("key", "K3")
class AttenuatedKey(MetricKey):
    """Query code is the mean code over the whole prior, including all its components."""

    def _query_code(self, prior: Belief) -> np.ndarray:
        codes = encode_uncertain(prior.means[:, :2], prior.covs[:, :2, :2], self.w)
        return prior.weights @ codes


@register("key", "K4")
class RerankKey(AppearanceKey):
    def __init__(
        self,
        shortlist: int = 50,
        rank: str = "nearest",
        weight: float = 0.5,
        length_scale: float = 5.0,
    ) -> None:
        if rank not in ("nearest", "expected"):
            raise ValueError(f"unknown rank {rank!r}")
        self.shortlist, self.rank = shortlist, rank
        self.weight, self.scale = weight, length_scale

    def n_fetch(self, k: int) -> int:
        return self.shortlist

    def rescore(self, candidates: Candidates, appearance: np.ndarray, prior: Belief) -> np.ndarray:
        x = candidates.poses[:, :2]
        if self.rank == "nearest":
            return -np.linalg.norm(x - prior.means[prior.best, :2], axis=1)
        position = sum(
            w * expected_kernel(x, mean[:2], cov[:2, :2], self.scale)
            for w, mean, cov in zip(prior.weights, prior.means, prior.covs, strict=True)
        )
        return candidates.similarity + self.weight * position


@register("key", "K5")
class GatedKey(AppearanceKey):
    """Drops entries outside the chi-square gate of every component; appearance ranks the rest.

    ``pad`` (metres) covers viewpoint offset. This fetches every eligible entry, so its cost here
    is linear in the map; a real system would use a spatial grid.
    """

    def __init__(self, gate: float = 0.99, pad: float = 1.5) -> None:
        self.limit, self.pad = float(chi2.ppf(gate, 2)), pad

    def n_fetch(self, k: int) -> int:
        return EVERYTHING

    def rescore(self, candidates: Candidates, appearance: np.ndarray, prior: Belief) -> np.ndarray:
        inside = np.zeros(len(candidates), bool)
        for mean, cov in zip(prior.means, prior.covs, strict=True):
            s = candidates.covs[:, :2, :2] + cov[:2, :2] + self.pad**2 * np.eye(2)
            d = candidates.poses[:, :2] - mean[:2]
            distance = np.einsum("ki,ki->k", d, np.linalg.solve(s, d[..., None])[..., 0])
            inside |= distance <= self.limit
        return np.where(inside, candidates.similarity, -np.inf)
