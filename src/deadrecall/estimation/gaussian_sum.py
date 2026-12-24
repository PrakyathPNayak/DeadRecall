"""``F2``: a Gaussian-sum filter. It holds several hypotheses instead of choosing at each match.

**One update.** Every branch of the prior opens a child for each measurement component inside its
gate, and a child for null. The evidence is F1's: ``weight_j * N(residual_j; 0, S_j)`` against
``null_weight / area``. Write ``E`` for the total of a branch's matches, in units of null. The null
child keeps its parent's pose, covariance and weight; the match children share the gain. Weights are
then normalised over all branches, so a branch whose looks keep matching gains on the others.

**Repeated looks (PROJECT.md 3.4).** The robot sees each place several times in passing. Those looks
are one piece of evidence, and so are the merged candidates in ``D3``. Multiplying them would make a
wrong branch certain within a second. A look is therefore spread over ``look_length`` metres of
travel: with ``a = min(1, distance moved / look_length)`` a branch gains ``(1 + E)^a`` instead of
``1 + E``. The null child gets 1 of that and the match children ``(1 + E)^a - 1``. However often a
place is seen while it is passed, null keeps 1 and the matches gain E in total, exactly as one look
would give. A robot that stands still learns nothing new. The default, 3 m, is D3's
``merge_radius``: the distance within which that decoder counts entries as one place.
``look_length = 0`` counts every look in full. This handles repeats in passing only. Drift shared by
a whole stretch of remembered path is a longer correlation that no weight here accounts for.

**When covariance intersection declines** (``omega = 1``) the match child is identical to the null
child. The two are one hypothesis, so their weights are added: the pose stays, the evidence counts.

**Merging must not bring F1 back.** Moment-matching a doubtful branch into its parent is the soft
update that lost F1 at alias x40. Two branches merge only if they are nearly the same: a
Bhattacharyya distance below ``merge_sigma^2 / 8``, which is ``merge_sigma`` standard deviations for
equal covariances. The weight of a branch plays no part in that test. The heavier branch keeps its
pose, and its covariance takes in the lighter one's as a second moment about that pose.

Branches lighter than ``prune`` are dropped, then the lightest beyond ``max_branches``. That is
probability thrown away. ``info["discarded"]`` reports the total of a step and ``info["capped"]``
the part that is due to ``max_branches``.

``responsibilities`` and ``null_weight`` say what this one look shows, averaged over the prior
branches by weight. They are not reduced by ``look_length``. ``accepted`` means that the posterior
changed, which includes a change of weights only; ``info["moved"]`` says whether the heaviest pose
did. All state is in the belief.
"""

from __future__ import annotations

import numpy as np

from deadrecall.contracts import Belief, FusionResult, StepContext, wrap_angle
from deadrecall.estimation._gaussian import residual, symmetric
from deadrecall.estimation.ekf import MIN_OMEGA, _Ekf, _per_candidate
from deadrecall.registry import register


def ci_omegas(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """``ekf.ci_omega`` for M pairs at once, by bisection on the same concave objective."""
    n, d = p.shape[-1], r.shape[-1]
    a = np.maximum(np.linalg.eigvals(np.linalg.solve(r, p[:, :d, :d])).real, 0.0)
    low, high = np.full(len(p), MIN_OMEGA), np.ones(len(p))

    def slope(w):
        w = w[:, None]
        return (n - d) / w[:, 0] + np.sum((1 - a) / (w + (1 - w) * a), axis=1)

    declined, floor = slope(high) >= 0, slope(low) <= 0
    for _ in range(32):
        mid = 0.5 * (low + high)
        up = slope(mid) > 0
        low, high = np.where(up, mid, low), np.where(up, high, mid)
    return np.where(declined, 1.0, np.where(floor, MIN_OMEGA, 0.5 * (low + high)))


def kalman_updates(mean, p, z, r) -> tuple[np.ndarray, np.ndarray]:
    """``ekf.kalman_update`` for M pairs at once."""
    d = z.shape[-1]
    gain = np.swapaxes(np.linalg.solve(symmetric(p[:, :d, :d] + r), p[:, :d, :]), 1, 2)
    new = mean + np.einsum("mij,mj->mi", gain, residual(z, mean[:, :d]))
    if new.shape[1] == 3:
        new[:, 2] = wrap_angle(new[:, 2])
    a = np.tile(np.eye(p.shape[-1]), (len(p), 1, 1))
    a[:, :, :d] -= gain
    return new, symmetric(
        a @ p @ np.swapaxes(a, 1, 2) + gain @ r @ np.swapaxes(gain, 1, 2)
    )


@register("fusion", "F2")
class GaussianSum(_Ekf):
    def __init__(
        self,
        area: float = 10_000.0,
        look_length: float = 3.0,
        merge_sigma: float = 0.5,
        prune: float = 1e-4,
        max_branches: int = 30,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if not area > 0:
            raise ValueError("area must be positive")
        if look_length < 0 or merge_sigma < 0:
            raise ValueError("look_length and merge_sigma must not be negative")
        if not 0 <= prune < 1 or max_branches < 1:
            raise ValueError("prune must be in [0, 1) and max_branches at least 1")
        self.area = float(area)
        self.look_length = float(look_length)
        self.merge_sigma = float(merge_sigma)
        self.prune = float(prune)
        self.max_branches = int(max_branches)

    def update(self, prior: Belief, measurement: Belief, context: StepContext) -> FusionResult:
        b, h, d = len(prior.weights), len(measurement.weights), measurement.dim
        if b == 0:
            raise ValueError("F2 needs a prior with at least one component")
        w = prior.weights / prior.weights.sum()
        nothing = FusionResult(
            prior,
            responsibilities=_per_candidate(np.zeros(h), context),
            info={"branches": b, "heaviest": float(w.max()), "moved": False, "discarded": 0.0,
                  "capped": 0.0},
        )
        used = np.flatnonzero(measurement.weights > 0)
        if len(used) == 0:
            return nothing
        z, r = measurement.means[used], symmetric(measurement.covs[used])
        match = self._evidence(prior, z, r, measurement.weights[used])  # (B, J)
        null = measurement.null_weight / (self.area * (2 * np.pi if d == 3 else 1.0))
        total = match.sum(axis=1) + null
        if not match.any():
            return nothing

        look = (w @ match) / (w @ total)
        resp = np.zeros(h)
        resp[used] = look
        report = dict(
            responsibilities=_per_candidate(resp, context),
            null_weight=float((w @ np.full(b, null)) / (w @ total)),
        )

        moved = float(np.hypot(*context.odom_delta[:2]))
        a = 1.0 if self.look_length == 0 else min(1.0, moved / self.look_length)
        scale = total.max()  # common to all branches, so it cancels
        stay = w * (null / scale) ** a
        gain = w * (total / scale) ** a - stay
        share = match / np.where(match.any(axis=1), match.sum(axis=1), 1.0)[:, None]
        born = np.maximum(gain, 0.0)[:, None] * share
        everything = stay.sum() + born.sum()
        stay, born = stay / everything, born / everything

        i, j = np.nonzero(born > self.prune)
        lost = float(born.sum() - born[i, j].sum())
        means, covs, omega = self._fuse_all(prior.means[i], prior.covs[i], z[j], r[j])
        same = omega == 1.0
        np.add.at(stay, i[same], born[i, j][same])
        weights = np.concatenate([stay, born[i, j][~same]])
        means = np.concatenate([prior.means, means[~same]])
        covs = np.concatenate([prior.covs, covs[~same]])
        means, covs, weights, dropped, capped = self._reduce(means, covs, weights)

        info = {"branches": len(weights), "discarded": lost + dropped, "capped": capped}
        old = prior.means[prior.best]
        new = means[np.argmax(weights)]
        if len(weights) == b and np.array_equal(means, prior.means) and np.allclose(
            weights, w, rtol=0, atol=1e-12
        ) and np.array_equal(covs, prior.covs):
            return FusionResult(prior, **report, info={**nothing.info, **info})
        return FusionResult(
            Belief(means, covs, weights), accepted=True, **report,
            info={**info, "heaviest": float(weights.max()), "moved": not np.array_equal(old, new)},
        )

    def _evidence(self, prior: Belief, z, r, weights) -> np.ndarray:
        """``weight_j * N(residual; 0, S)`` for every branch and component, 0 outside the gate."""
        d = z.shape[1]
        e = np.stack([residual(z, m[:d]) for m in prior.means])
        s = symmetric(prior.covs[:, None, :d, :d] + r[None])
        nis = np.sum(e * np.linalg.solve(s, e[..., None])[..., 0], axis=-1)
        log_n = -0.5 * (nis + np.linalg.slogdet(s)[1] + d * np.log(2 * np.pi))
        return np.where(nis <= self._limit[d], weights * np.exp(log_n), 0.0)

    def _fuse_all(self, mean, p, z, r):
        if len(mean) == 0:
            return mean, p, np.zeros(0)
        if self.correlation != "ci":
            scale = self.inflation if self.correlation == "inflate" else 1.0
            return *kalman_updates(mean, p, z, r * scale), np.zeros(len(mean))
        w = ci_omegas(p, r)
        k = np.where(w == 1.0, 0.5, w)[:, None, None]  # declined rows are ignored by the caller
        return *kalman_updates(mean, p / k, z, r / (1 - k)), w

    def _reduce(self, means, covs, weights):
        """Merge near-identical branches, then prune and cap. Heaviest first in the result."""
        order = np.argsort(-weights, kind="stable")
        means, covs, weights = means[order], covs[order], weights[order]
        _, logdet = np.linalg.slogdet(covs)
        limit = self.merge_sigma**2 / 8
        free = weights > 0
        kept_m, kept_p, kept_w = [], [], []
        for lead in range(len(weights)):
            if not free[lead]:
                continue
            free[lead] = False
            mean, cov, weight = means[lead], covs[lead], weights[lead]
            rest = np.flatnonzero(free)
            if len(rest) and limit > 0:
                off = residual(means[rest], mean)
                middle = 0.5 * (covs[rest] + cov)
                nis = np.sum(off * np.linalg.solve(middle, off[..., None])[..., 0], axis=1)
                shape = np.linalg.slogdet(middle)[1] - 0.5 * (logdet[rest] + logdet[lead])
                close = nis / 8 + shape / 2 < limit
                near = rest[close]
                if len(near):
                    off = off[close]
                    v = weights[near]
                    total = weight + v.sum()
                    cov = symmetric(
                        (weight * cov + np.einsum("m,mij->ij", v, covs[near])
                         + np.einsum("m,mi,mj->ij", v, off, off)) / total
                    )
                    weight = total
                    free[near] = False
            kept_m.append(mean)
            kept_p.append(cov)
            kept_w.append(weight)
        w = np.array(kept_w)
        order = np.argsort(-w, kind="stable")
        order = order[(w[order] >= self.prune) | (np.arange(len(order)) == 0)]
        capped = float(w[order[self.max_branches :]].sum())
        order = order[: self.max_branches]
        kept = w[order].sum()
        return (np.array(kept_m)[order], np.array(kept_p)[order], w[order] / kept,
                float(w.sum() - kept), capped)
