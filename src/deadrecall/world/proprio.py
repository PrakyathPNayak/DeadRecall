"""``wheel_gyro``: planar dead reckoning from forward speed and yaw rate.

Sensor model, with sample period dt (every sigma is a density, so drift does not depend on dt):

    v_k     = (1 + s) v_true  + sigma_v     / sqrt(dt) * n      sigma_v      m / sqrt(s)
    omega_k = omega_true + b_k + sigma_omega / sqrt(dt) * n      sigma_omega  rad / sqrt(s)
    b_k     = b_{k-1} + sigma_bias * sqrt(dt) * n,  b_0 = 0      sigma_bias   rad/s / sqrt(s)
    s       ~ N(0, sigma_scale^2), one draw per run              sigma_scale  dimensionless

The errors ``b`` and ``s`` persist from step to step. An exact covariance needs them in the state,
but the shared belief is 3D, so two terms are approximated. The model keeps no hidden state:
``predict`` depends only on its arguments, so one instance may serve several chains, such as the
main belief and an odometry increment that starts from zero covariance.

* **Gyro bias.** What matters is ``c = Cov(pose error, b)``. We assume that the bias reaches the
  pose through heading: ``c = Cov(theta, b) * P[:, theta] / P[theta, theta]``. Here
  ``Cov(theta, b)`` takes its exact dead-reckoning value ``sigma_bias^2 t^2 / 2``, capped at
  correlation 1, which is ``sqrt(Var(b) * P[theta, theta])``. The cap keeps P positive
  semidefinite, and takes over after a fix has shrunk P or when a chain starts mid-run. For
  uncorrected dead reckoning the heading variance is exact and the position variance approximate.
  ``t`` is the time since the bias was last zero, read from ``ProprioSamples.t``, so logs must
  count time from the start of the run.
* **Wheel scale.** The true error, ``s`` times displacement, grows linearly on a straight line and
  returns to zero on a closed loop. We use white along-track noise that has the same variance on a
  straight of ``scale_length`` metres: too large for shorter moves and for closed loops, too small
  for longer straights.

Measured on ``fig8`` with 300 seeds (``tests/world/test_world_proprio.py``), the mean NEES is 2.1 to
3.9 where 3 is ideal: cautious over 10 m, somewhat overconfident over 100 to 300 m.

``b`` and ``s`` are never estimated. A fusion rule cannot learn them through this model.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from deadrecall.contracts import Belief, ProprioSamples, SensorLog, wrap_angle
from deadrecall.registry import build, register


class Track(NamedTuple):
    """Dead-reckoned poses at chosen samples of a log."""

    index: np.ndarray  # (K,) index into log.t
    t: np.ndarray  # (K,)
    means: np.ndarray  # (K, 3)
    covs: np.ndarray  # (K, 3, 3)


@register("proprio", "wheel_gyro")
class WheelGyro:
    """Pass ``nominal=log.nominal``. A sigma given explicitly wins over the one in ``nominal``."""

    def __init__(
        self,
        nominal: dict[str, float] | None = None,
        sigma_v: float | None = None,
        sigma_omega: float | None = None,
        sigma_bias: float | None = None,
        sigma_scale: float | None = None,
        scale_length: float = 50.0,
    ) -> None:
        nominal = {"sigma_scale": 0.0, **(nominal or {})}

        def pick(name: str, given: float | None) -> float:
            if given is None and name not in nominal:
                raise ValueError(f"wheel_gyro needs {name}, given directly or in nominal")
            value = float(nominal[name] if given is None else given)
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
            return value

        self.sigma_v = pick("sigma_v", sigma_v)
        self.sigma_omega = pick("sigma_omega", sigma_omega)
        self.sigma_bias = pick("sigma_bias", sigma_bias)
        self.sigma_scale = pick("sigma_scale", sigma_scale)
        self.scale_length = pick("scale_length", scale_length)

    def predict(self, belief: Belief, samples: ProprioSamples, dt: float) -> Belief:
        if belief.dim != 3:
            raise ValueError(f"wheel_gyro needs a 3D belief, got {belief.dim}D")
        if len(belief.weights) == 0 or len(samples.t) == 0:
            return belief
        means, covs = self.propagate(
            belief.means, belief.covs, samples.t, samples.v, samples.omega, dt
        )
        return Belief(means[-1], covs[-1], belief.weights, belief.null_weight)

    def propagate(self, mean, cov, t, v, omega, dt: float, record=None):
        """Integrate S samples for B poses at once.

        ``mean`` (B, 3), ``cov`` (B, 3, 3), ``t`` (S,). ``v`` and ``omega`` are (S,), shared by all
        poses, or (S, B). Returns means (K, B, 3) and covs (K, B, 3, 3) after each sample index in
        ``record``, which must increase; the default is the last sample only.
        """
        mean, cov = np.asarray(mean, float), np.asarray(cov, float)
        n, size = len(t), len(mean)
        record = np.array([n - 1]) if record is None else np.asarray(record)
        v, omega = (np.asarray(a, float).reshape(n, -1) for a in (v, omega))
        turn = np.cumsum(omega * dt, axis=0)
        mid = mean[:, 2] + turn - 0.5 * dt * omega
        cos, sin = np.cos(mid), np.sin(mid)
        dx, dy = v * dt * cos, v * dt * sin
        means = np.empty((len(record), size, 3))
        means[..., 0] = mean[:, 0] + np.cumsum(dx, axis=0)[record]
        means[..., 1] = mean[:, 1] + np.cumsum(dy, axis=0)[record]
        means[..., 2] = wrap_angle(mean[:, 2] + turn[record])

        t1 = np.maximum(np.asarray(t, float), 0.0)
        t0 = np.maximum(t1 - dt, 0.0)
        bias_var = self.sigma_bias**2 * t1
        cov_tb = 0.5 * self.sigma_bias**2 * t0 * t1  # Cov(theta, b) in dead reckoning from t = 0
        q_turn = self.sigma_omega**2 * dt + bias_var * dt**2
        q_along = self.sigma_v**2 * dt + self.sigma_scale**2 * self.scale_length * np.abs(v) * dt
        q_along = np.broadcast_to(q_along, mid.shape)

        rows = [bias_var, cov_tb, q_turn, dx, dy, cos, sin, q_along]
        xx, xy, yy, xt, yt, tt = (
            cov[:, i, j] for i, j in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2))
        )
        if size == 1:  # Python floats are several times faster than arrays of length one
            rows = [r.ravel().tolist() for r in rows]
            xx, xy, yy, xt, yt, tt = (float(a[0]) for a in (xx, xy, yy, xt, yt, tt))
        unique = np.empty((len(record), 6, size))
        slot = {int(k): i for i, k in enumerate(record)}
        for k, (b, c, q, dxk, dyk, ck, sk, qa) in enumerate(zip(*rows, strict=True)):
            # Correlation of the pose with the bias, as a multiple of P[:, theta].
            if size == 1:
                r = min(c, (b * tt) ** 0.5) / tt if tt > 0 else 0.0
            else:
                r = np.minimum(c, np.sqrt(b * tt)) / np.where(tt > 0, tt, 1.0)
            # P <- F P F', where F = I + (fx, fy, 0) e_theta'
            fx, fy = -dyk, dxk
            xx = xx + 2 * fx * xt + fx * fx * tt
            xy = xy + fx * yt + fy * xt + fx * fy * tt
            yy = yy + 2 * fy * yt + fy * fy * tt
            xt, yt = xt + fx * tt, yt + fy * tt
            # A yaw-rate error e moves the pose by e * dt * (fx / 2, fy / 2, 1).
            hx, hy, r = 0.5 * fx, 0.5 * fy, r * dt
            gx, gy, gt = r * xt, r * yt, r * tt
            xx = xx + 2 * hx * gx + q * hx * hx + qa * ck * ck
            xy = xy + hx * gy + hy * gx + q * hx * hy + qa * ck * sk
            yy = yy + 2 * hy * gy + q * hy * hy + qa * sk * sk
            xt = xt + hx * gt + gx + q * hx
            yt = yt + hy * gt + gy + q * hy
            tt = tt + 2 * gt + q
            if k in slot:
                for i, value in enumerate((xx, xy, yy, xt, yt, tt)):
                    unique[slot[k], i] = value
        covs = unique[:, [0, 1, 3, 1, 2, 4, 3, 4, 5]].reshape(len(record), 3, 3, size)
        return means, np.moveaxis(covs, -1, 1)


def dead_reckon(log: SensorLog, model: WheelGyro | None = None, index=None) -> Track:
    """Integrate a log from (0, 0, 0) with no corrections.

    ``model`` defaults to ``wheel_gyro`` with the log's datasheet noise. Reports the pose at the
    samples in ``index``, by default ``log.obs_index``, where the estimator also reports.
    ``np.arange(len(log.t))`` gives every sample.
    """
    if model is None:
        model = build("proprio", {"name": "wheel_gyro", "nominal": log.nominal})
    index = log.obs_index if index is None else np.asarray(index)
    means, covs = model.propagate(
        np.zeros((1, 3)), np.zeros((1, 3, 3)), log.t, log.v, log.omega, log.dt, index
    )
    return Track(index, log.t[index], means[:, 0], covs[:, 0])
