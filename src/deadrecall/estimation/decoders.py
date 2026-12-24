"""Decoders: from retrieved candidates to a position measurement (D = 2).

Rules that hold for every decoder here:

* **The prior is never used.** ``decode`` receives it because the protocol says so; fusion applies
  it.
* **Appearance is scored here and nowhere else.** The weights and ``null_weight`` that leave a
  decoder already contain the appearance ratio and the prior odds of "none of these". A fusion rule
  multiplies them by a spatial term only, so appearance cannot be counted twice.
* **Row k belongs to candidate k** for D0 and D3 (H = K), with weight 0 for candidates that were
  not chosen or were merged. Fusion can then report responsibilities per candidate. D1 returns one
  component that belongs to no candidate.
* **Agreement is not precision.** Neighbours of one place share the drift of the lap that wrote
  them, so covariances are averaged and widened by their spread, never divided by a count.

Each entry's position covariance is its stored covariance plus ``sigma_place`` squared: the robot
is near the remembered place, not on it.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from deadrecall.contracts import AppearanceModel, Belief, Candidates
from deadrecall.estimation._gaussian import moment_match, symmetric
from deadrecall.registry import register


class _Decoder:
    def __init__(
        self, sigma_place: float = 1.5, appearance_model: AppearanceModel | None = None
    ) -> None:
        if not sigma_place > 0:
            raise ValueError("sigma_place must be positive")
        self.sigma_place = float(sigma_place)
        self.appearance_model = appearance_model

    def _positions(self, c: Candidates) -> tuple[np.ndarray, np.ndarray]:
        covs = symmetric(np.array(c.covs[:, :2, :2], float)) + self.sigma_place**2 * np.eye(2)
        return np.array(c.poses[:, :2], float), covs


@register("decoder", "D0")
class TopOne(_Decoder):
    """The best-ranked candidate, by whatever score the key used."""

    def decode(self, candidates: Candidates, prior: Belief) -> Belief:
        if len(candidates) == 0:
            return Belief.nothing(2)
        weights = np.zeros(len(candidates))
        weights[0] = 1.0  # candidates arrive best first
        return Belief(*self._positions(candidates), weights)


@register("decoder", "D1")
class WeightedMean(_Decoder):
    """One Gaussian at the mean of the retrieved positions.

    Weights are the calibrated ratios, or non-negative cosines without a model. With
    ``include_spread`` (the default) the covariance admits how far apart the candidates are, so an
    aliased mean is wrong but vague. Without it the mean is wrong and confident, as in Pilot A.
    """

    def __init__(self, include_spread: bool = True, **kwargs) -> None:
        super().__init__(**kwargs)
        self.include_spread = bool(include_spread)

    def decode(self, candidates: Candidates, prior: Belief) -> Belief:
        if len(candidates) == 0:
            return Belief.nothing(2)
        if self.appearance_model is not None:
            lr = np.asarray(self.appearance_model.log_ratio(candidates.similarity), float)
            w = np.exp(lr - logsumexp(lr))
        else:
            w = np.maximum(candidates.similarity, 0.0) + 1e-12
            w = w / w.sum()
        means, covs = self._positions(candidates)
        mean, cov = moment_match(means, covs, w, means[0])
        if not self.include_spread:
            cov = symmetric(np.einsum("h,hij->ij", w, covs))
        return Belief.single(mean, cov)


@register("decoder", "D3")
class MixtureNull(_Decoder):
    """A Gaussian per distinct place, plus "none of these".

    **Weights.** A place gets (prior mass that the robot is there) * (its appearance ratio), and
    null gets the remaining prior mass. ``place_prior`` sets the prior mass of one place:

    * ``"occupancy"`` (default): ``(1 - null_prior) * 2 pi sigma_place^2 / area``, its share of a
      world of ``area`` square metres. The rest of the world, visited or not, stays with null at
      its average ratio of 1. With the same ``area`` in F1 the area cancels, and a place competes
      with null as ``ratio * (chance that the prior puts the robot there)``. **Keep the two equal.**
    * ``"entry"``: the ``K`` retrieved of ``N = n_searched`` entries hold
      ``(1 - null_prior) * K / N``, shared equally by the distinct places among them. The total does
      not depend on how entries merge, and a place seen ten times counts no more than one seen
      once. This assumes the robot stands
      in mapped territory with probability ``1 - null_prior``. That is right for a complete map and
      badly wrong on the first lap of an online one, where look-alikes then win. Null also gets the
      chance that the match exists but was not retrieved,
      ``(1 - null_prior) * (N - K) / N * min(1, lowest retrieved ratio)``.

    **Known limit of** ``"occupancy"``. Null's share is fixed here, before F1 knows where the robot
    is. If the robot is surely at a known place, null should shrink towards ``null_prior`` and does
    not. For one isolated place this favours null: by up to 0.03 at a ratio of 35 and about 0.11 at
    a ratio of 8, fading as the robot becomes less certain.

    **Known limit of both.** Look-alikes lost to the top-K cut are scored at a ratio of at most 1,
    so the ones that were retrieved are over-believed. This matters when many places share a look
    and K is small (reports/review/phase1_parts.md, E4).

    Neither divides by K: being in the top K of many look-alikes is not evidence.

    **Near-duplicates.** Candidates are visited by falling ratio. Each joins the first leader within
    ``merge_radius`` metres, or leads a new place. The place gets its leader's ratio once: not the
    sum or product over members, because they are repeated looks from one drifting trajectory. Its
    mean and covariance are the ratio-weighted average with spread. Distances are to leaders only,
    so entries strung along a path cannot chain into one blob.
    """

    def __init__(
        self,
        null_prior: float = 0.1,
        merge_radius: float = 3.0,
        place_prior: str = "occupancy",
        area: float = 10_000.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if self.appearance_model is None:
            raise ValueError("D3 needs a fitted appearance_model: raw cosine is not a probability")
        if not 0 < null_prior < 1:
            raise ValueError("null_prior must be between 0 and 1")
        if merge_radius < 0 or not area > 0:
            raise ValueError("merge_radius must not be negative and area must be positive")
        if place_prior not in ("occupancy", "entry"):
            raise ValueError("place_prior must be 'occupancy' or 'entry'")
        self.null_prior = float(null_prior)
        self.merge_radius = float(merge_radius)
        self.place_prior = place_prior
        self.area = float(area)

    def _prior_mass(self, candidates: Candidates, places: int, lowest: float) -> tuple:
        """Prior mass of one place, and of null."""
        known = 1 - self.null_prior
        if self.place_prior == "occupancy":
            total = max(self.area / (2 * np.pi * self.sigma_place**2), places)
            return known / total, 1 - known * places / total
        k = len(candidates)
        n = max(int(candidates.n_searched), k)
        missed = known * (n - k) / n * np.exp(min(0.0, lowest))
        return known * k / n / places, self.null_prior + missed

    def _merge(self, means: np.ndarray, log_ratio: np.ndarray) -> dict[int, list[int]]:
        places: dict[int, list[int]] = {}
        for k in np.argsort(-log_ratio, kind="stable").tolist():
            for leader, members in places.items():
                if np.hypot(*(means[k] - means[leader])) <= self.merge_radius:
                    members.append(k)
                    break
            else:
                places[k] = [k]
        return places

    def decode(self, candidates: Candidates, prior: Belief) -> Belief:
        k = len(candidates)
        if k == 0:
            return Belief.nothing(2)
        lr = np.asarray(self.appearance_model.log_ratio(candidates.similarity), float)
        means, covs = self._positions(candidates)
        new_means, new_covs = means.copy(), covs.copy()
        places = self._merge(means, lr)
        place_mass, null_mass = self._prior_mass(candidates, len(places), float(lr.min()))
        log_w = np.full(k, -np.inf)
        for leader, m in places.items():
            log_w[leader] = np.log(place_mass) + lr[leader]
            if len(m) > 1:
                w = np.exp(lr[m] - logsumexp(lr[m]))
                new_means[leader], new_covs[leader] = moment_match(
                    means[m], covs[m], w, means[leader]
                )
        log_null = np.log(null_mass)
        total = logsumexp(np.append(log_w, log_null))
        weights = np.exp(log_w - total)
        return Belief(new_means, new_covs, weights, float(np.exp(log_null - total)))
