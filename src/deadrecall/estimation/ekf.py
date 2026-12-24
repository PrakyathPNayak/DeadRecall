"""Filter fusion: ``F0`` gated EKF and ``F1`` probabilistic-association EKF.

**Correlation** (PROJECT.md 3.4, trap 1). A remembered position carries the drift of the lap that
wrote it, and so does the current pose. ``correlation`` picks the answer:

* ``"ci"`` covariance intersection: update with ``P / w`` and ``R / (1 - w)``, which stays
  consistent for *any* cross-correlation if P and R are each honest. ``w`` minimises the posterior
  log-determinant; the trace would add square metres to square radians. For a position fix on a
  three-state pose the optimum is ``w = 1``, no update at all, until
  ``trace(P_xy R^-1) > 3``: memory is ignored until the robot is less certain than the memory.
* ``"inflate"`` multiplies R by ``inflation``. A heuristic that delays overconfidence and does not
  prevent it: repeated fixes from the same entries still shrink the covariance without limit.
  ``tests/estimation/test_correlation.py`` shows it failing.
* ``"none"`` treats a fix as independent. Right for a surveyed map, wrong for online memory.

Gates and responsibilities use ``S = H P H' + R`` in all three modes, so the mode changes the
size of the update and never the choice of candidate.

**Appearance is not used here.** It is already in the measurement's weights and ``null_weight``
(see ``decoders``). F1 multiplies those by the spatial term only.

Neither rule moves submaps: ``submap_corrections`` is always empty.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import chi2

from deadrecall.contracts import Belief, FusionResult, StepContext, wrap_angle
from deadrecall.estimation._gaussian import moment_match, residual, symmetric
from deadrecall.registry import register

CORRELATIONS = ("ci", "inflate", "none")
MIN_OMEGA = 1e-6


def ci_omega(p: np.ndarray, r: np.ndarray) -> float:
    """Weight on the prior that minimises log det of the fused covariance.

    ``r`` measures the first D of the n states. With ``a`` the eigenvalues of ``R^-1 P_DD``, the
    objective is ``(n - D) log w + sum log(w + (1 - w) a)``, which is concave in w.
    """
    n, d = len(p), len(r)
    a = np.maximum(np.linalg.eigvals(np.linalg.solve(r, p[:d, :d])).real, 0.0)

    def slope(w):
        return (n - d) / w + np.sum((1 - a) / (w + (1 - w) * a))

    if slope(1.0) >= 0:
        return 1.0
    if slope(MIN_OMEGA) <= 0:
        return MIN_OMEGA
    return float(brentq(slope, MIN_OMEGA, 1.0, xtol=1e-9))


def kalman_update(
    mean: np.ndarray, p: np.ndarray, z: np.ndarray, r: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Joseph-form update with a direct measurement of the first D states."""
    d = len(z)
    gain = np.linalg.solve(symmetric(p[:d, :d] + r), p[:d, :]).T
    new = mean + gain @ residual(z, mean[:d])
    if len(new) == 3:
        new[2] = wrap_angle(new[2])
    a = np.eye(len(p))
    a[:, :d] -= gain
    return new, symmetric(a @ p @ a.T + gain @ r @ gain.T)


class _Ekf:
    def __init__(
        self, gate: float = 0.99, correlation: str = "ci", inflation: float = 4.0
    ) -> None:
        if not 0 < gate <= 1:
            raise ValueError("gate must be in (0, 1]")
        if correlation not in CORRELATIONS:
            raise ValueError(f"correlation must be one of {CORRELATIONS}")
        if inflation < 1:
            raise ValueError("inflation must be at least 1")
        self.gate = float(gate)
        self.correlation = correlation
        self.inflation = float(inflation)
        self._limit = {d: float(chi2.ppf(gate, d)) for d in (2, 3)}  # infinite at gate = 1

    def reset(self) -> None:
        """Nothing to forget: all state is in the belief."""

    @staticmethod
    def _state(prior: Belief) -> tuple[np.ndarray, np.ndarray]:
        if len(prior.weights) != 1:
            raise ValueError("F0 and F1 need a prior with exactly one component")
        return np.array(prior.means[0], float), symmetric(np.array(prior.covs[0], float))

    @staticmethod
    def _score(mean, p, z, r) -> tuple[float, float]:
        """Squared Mahalanobis distance of the residual, and its log density."""
        d = len(z)
        s, e = symmetric(p[:d, :d] + r), residual(z, mean[:d])
        nis = float(e @ np.linalg.solve(s, e))
        return nis, -0.5 * (nis + np.linalg.slogdet(s)[1] + d * np.log(2 * np.pi))

    def _fuse(self, mean, p, z, r) -> tuple[np.ndarray, np.ndarray, float]:
        """Posterior for one component. The last value is CI's weight on the prior."""
        if self.correlation == "ci":
            w = ci_omega(p, r)
            if w == 1.0:
                return mean, p, 1.0
            return *kalman_update(mean, p / w, z, r / (1 - w)), w
        scale = self.inflation if self.correlation == "inflate" else 1.0
        return *kalman_update(mean, p, z, r * scale), 0.0


def _per_candidate(values: np.ndarray, context: StepContext) -> np.ndarray:
    """Component values as candidate values, if the decoder kept one row per candidate."""
    return values if len(values) == len(context.candidates) else np.zeros(0)


@register("fusion", "F0")
class GatedEkf(_Ekf):
    """Trusts the heaviest component completely, or not at all if it fails the gate.

    ``null_weight`` in the result is 0 or 1: this rule makes a hard decision, whatever null weight
    the decoder reported.
    """

    def update(self, prior: Belief, measurement: Belief, context: StepContext) -> FusionResult:
        h = len(measurement.weights)
        resp = np.zeros(h)
        if h == 0 or measurement.weights.max() <= 0:
            return FusionResult(prior, responsibilities=_per_candidate(resp, context))
        mean, p = self._state(prior)
        j = measurement.best
        z, r = measurement.means[j], symmetric(measurement.covs[j])
        nis, _ = self._score(mean, p, z, r)
        if nis > self._limit[len(z)]:
            return FusionResult(
                prior, responsibilities=_per_candidate(resp, context), info={"nis": nis}
            )
        resp[j] = 1.0
        new_mean, new_p, omega = self._fuse(mean, p, z, r)
        return FusionResult(
            prior if omega == 1.0 else Belief.single(new_mean, new_p),
            responsibilities=_per_candidate(resp, context),
            null_weight=0.0,
            accepted=omega != 1.0,
            info={"nis": nis, "omega": omega},
        )


@register("fusion", "F1")
class ProbabilisticEkf(_Ekf):
    """Weighs every component by how well it fits, and keeps the doubt in the covariance.

    ``responsibility_j`` is proportional to ``weight_j * N(residual_j; 0, S_j)``. Null competes with
    ``null_weight / area``, or ``null_weight / (2 pi area)`` if a heading is measured. ``area`` is a
    guess in square metres, not the true map extent. Components outside the gate are dropped.

    **No update if null has more than ``max_null``** of the posterior. One Gaussian cannot hold
    "probably nothing, perhaps there": it moves a little towards every doubtful look-alike and its
    heading variance grows, step after step, until the filter is lost. The default, one half, means
    "act only if a match is more likely than not". It is a principle, not a tuned value. 1.0 gives
    the plain rule, which failed the first Phase 1 gate (reports/review/phase1_gate.md).

    The posterior is the moment-matched mixture of the per-component updates and the prior itself
    (null). Its spread-of-means term widens the covariance while the association is in doubt.
    """

    def __init__(self, area: float = 10_000.0, max_null: float = 0.5, **kwargs) -> None:
        super().__init__(**kwargs)
        if not area > 0:
            raise ValueError("area must be positive")
        if not 0 < max_null <= 1:
            raise ValueError("max_null must be in (0, 1]")
        self.max_null = float(max_null)
        self.area = float(area)

    def update(self, prior: Belief, measurement: Belief, context: StepContext) -> FusionResult:
        h, d = len(measurement.weights), measurement.dim
        mean, p = self._state(prior)
        log_b = np.full(h, -np.inf)
        nis = np.full(h, np.inf)
        for j in np.flatnonzero(measurement.weights > 0):
            z, r = measurement.means[j], symmetric(measurement.covs[j])
            nis[j], log_density = self._score(mean, p, z, r)
            if nis[j] <= self._limit[d]:
                log_b[j] = np.log(measurement.weights[j]) + log_density
        inside = np.flatnonzero(np.isfinite(log_b))
        if len(inside) == 0:
            return FusionResult(prior, responsibilities=_per_candidate(np.zeros(h), context))

        volume = self.area * (2 * np.pi if d == 3 else 1.0)
        null = measurement.null_weight
        log_null = np.log(null / volume) if null > 0 else -np.inf
        total = logsumexp(np.append(log_b, log_null))
        resp, beta_0 = np.exp(log_b - total), float(np.exp(log_null - total))
        best = int(np.argmax(resp[inside]))
        if beta_0 > self.max_null:
            return FusionResult(
                prior,
                responsibilities=_per_candidate(resp, context),
                null_weight=beta_0,
                info={"nis": float(nis[inside[best]])},
            )

        means, covs, weights, omegas = [mean], [p], [beta_0], []
        for j in inside:
            m_j, p_j, omega = self._fuse(
                mean, p, measurement.means[j], symmetric(measurement.covs[j])
            )
            means.append(m_j)
            covs.append(p_j)
            weights.append(resp[j])
            omegas.append(omega)
        changed = any(w != 1.0 for w in omegas)
        w = np.array(weights)
        new = moment_match(np.array(means), np.array(covs), w / w.sum(), mean)
        return FusionResult(
            Belief.single(*new) if changed else prior,
            responsibilities=_per_candidate(resp, context),
            null_weight=beta_0,
            accepted=changed,
            info={"nis": float(nis[inside[best]]), "omega": omegas[best]},
        )
