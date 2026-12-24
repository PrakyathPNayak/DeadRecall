"""The contract's (x, y, heading) covariance handed to GTSAM as it stands.

    uv run python reports/review/scripts/covariance_frames.py

Odometry over one 90 degree turn. ``odom_cov`` is documented as "in its own start frame", with
additive errors. A GTSAM BetweenFactor expects a tangent-space covariance at the end pose.
"""
import gtsam
import numpy as np
from deadrecall.contracts import Belief, ProprioSamples
from deadrecall.world.proprio import WheelGyro

n = 200
model = WheelGyro(sigma_v=0.3, sigma_omega=1e-4, sigma_bias=0.0)
v, omega = np.ones(n), np.full(n, np.pi / 2 / (n * 0.1))
omega[:] = 0
omega[-20:] = np.pi / 2 / 2.0  # 18 m straight, then a sharp left turn
b = model.predict(Belief.single(np.zeros(3), np.zeros((3, 3))),
                  ProprioSamples(0.1 * np.arange(1, n + 1), v, omega), 0.1)
delta, cov = b.means[0], b.covs[0]


def marginal(noise_cov):
    g, x = gtsam.NonlinearFactorGraph(), gtsam.Values()
    tight = gtsam.noiseModel.Isotropic.Sigma(3, 1e-6)
    g.add(gtsam.PriorFactorPose2(0, gtsam.Pose2(), tight))
    g.add(gtsam.BetweenFactorPose2(0, 1, gtsam.Pose2(*delta),
                                   gtsam.noiseModel.Gaussian.Covariance(noise_cov)))
    x.insert(0, gtsam.Pose2())
    x.insert(1, gtsam.Pose2(*delta))
    body = gtsam.Marginals(g, x).marginalCovariance(1)
    c, s = np.cos(delta[2]), np.sin(delta[2])
    r = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return r @ body @ r.T, r


world, r = marginal(cov)
right, _ = marginal(r.T @ cov @ r)
print("delta", delta.round(2))
print("true sd in x, y:            ", np.sqrt(np.diag(cov))[:2].round(3))
print("GTSAM, covariance as given: ", np.sqrt(np.diag(world))[:2].round(3))
print("GTSAM, rotated first:       ", np.sqrt(np.diag(right))[:2].round(3))
