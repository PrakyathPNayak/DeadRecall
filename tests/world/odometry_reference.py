"""Exact first-order covariance of dead reckoning, by summing the influence of every noise draw.

Independent of the recursion in ``world/proprio.py``: no state, no approximation of the bias or the
scale. It answers "does the simulator inject the noise it claims?", separately from "how good is the
3D approximation in ``wheel_gyro``?".
"""

import numpy as np

from deadrecall.contracts import wrap_angle


def exact_covariance(poses, t, dt, nominal, start, stop):
    """Covariance (3, 3), world axes, of the pose after sample ``stop - 1``.

    Starts with a perfectly known pose before sample ``start``. ``poses`` is the path (N, 3).
    """
    before = np.vstack([np.zeros(3), poses])[start:stop]
    now = poses[start:stop]
    step = now[:, :2] - before[:, :2]
    arm = now[-1, :2] - 0.5 * (now[:, :2] + before[:, :2])
    turn = np.stack([-arm[:, 1], arm[:, 0], np.ones(len(arm))], axis=1) * dt  # yaw-rate error
    along = np.hstack([step, np.zeros((len(step), 1))])  # relative speed error
    ds = np.linalg.norm(step, axis=1, keepdims=True)
    walk = np.cumsum(turn[::-1], axis=0)[::-1]  # a bias step at sample i acts from i onwards

    cov = nominal["sigma_v"] ** 2 / dt * (along / ds * dt).T @ (along / ds * dt)
    cov += nominal["sigma_omega"] ** 2 / dt * turn.T @ turn
    cov += nominal["sigma_bias"] ** 2 * dt * walk.T @ walk
    cov += nominal["sigma_bias"] ** 2 * (t[start] - dt) * np.outer(walk[0], walk[0])
    cov += nominal["sigma_scale"] ** 2 * np.outer(along.sum(axis=0), along.sum(axis=0))
    return cov


def nees(error, cov):
    """Normalised squared error of ``error`` (..., 3) under ``cov``, with the heading wrapped."""
    error = np.array(error)
    error[..., 2] = wrap_angle(error[..., 2])
    return np.einsum("...i,...i->...", error, np.linalg.solve(cov, error[..., None])[..., 0])
