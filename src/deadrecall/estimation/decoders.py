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

    **Weights.** Before looking, the match is one of the ``N = n_searched`` eligible entries with
    probability ``(1 - null_prior) / N`` each, or nothing with probability ``null_prior``. Each
    place is then multiplied by its appearance ratio, and null by 1. Dividing by N, not by K,
    matters: being in the top K of many look-alikes is not evidence.

    **The match may exist but not be retrieved.** That probability also goes to null:
    ``(1 - null_prior) * (N - K) / N * min(1, lowest retrieved ratio)``. For an appearance-ranked
    search this is an upper bound, close to exact when K cuts through a group of look-alikes. For
    keys that also rank by position it is only a guide.

    **Near-duplicates.** Candidates are visited by falling ratio. Each joins the first leader within
    ``merge_radius`` metres, or leads a new place. The place gets its leader's ratio once: not the
    sum or product over members, because they are repeated looks from one drifting trajectory. Its
    mean and covariance are the ratio-weighted average with spread. Distances are to leaders only,
    so entries strung along a path cannot chain into one blob. The cost is that null is somewhat
    favoured (by up to the number of stored visits per place); ``null_prior`` sets that balance.
    """

    def __init__(self, null_prior: float = 0.1, merge_radius: float = 3.0, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.appearance_model is None:
            raise ValueError("D3 needs a fitted appearance_model: raw cosine is not a probability")
        if not 0 < null_prior < 1:
            raise ValueError("null_prior must be between 0 and 1")
        if merge_radius < 0:
            raise ValueError("merge_radius must not be negative")
        self.null_prior = float(null_prior)
        self.merge_radius = float(merge_radius)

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
        n = max(int(candidates.n_searched), k)
        lr = np.asarray(self.appearance_model.log_ratio(candidates.similarity), float)
        means, covs = self._positions(candidates)
        new_means, new_covs = means.copy(), covs.copy()
        log_w = np.full(k, -np.inf)
        for leader, m in self._merge(means, lr).items():
            log_w[leader] = np.log1p(-self.null_prior) - np.log(n) + lr[leader]
            if len(m) > 1:
                w = np.exp(lr[m] - logsumexp(lr[m]))
                new_means[leader], new_covs[leader] = moment_match(
                    means[m], covs[m], w, means[leader]
                )
        missed = (1 - self.null_prior) * (n - k) / n * np.exp(min(0.0, float(lr.min())))
        log_null = np.log(self.null_prior + missed)
        total = logsumexp(np.append(log_w, log_null))
        weights = np.exp(log_w - total)
        return Belief(new_means, new_covs, weights, float(np.exp(log_null - total)))
