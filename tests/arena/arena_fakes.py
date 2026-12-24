"""Small stand-ins for the world and estimator plug-ins, so that arena is tested on its own.

Runs name this module under ``imports``, so spawned workers register the fakes as well.
"""

import importlib.util
import os
import pickle
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from deadrecall.contracts import (
    Belief,
    FusionResult,
    GroundTruth,
    SensorLog,
    compose,
    wrap_angle,
)
from deadrecall.registry import register

if importlib.util.find_spec("deadrecall.world.io") is None:  # until world/ is merged
    io = types.ModuleType("deadrecall.world.io")
    io.save_log = io.save_truth = lambda path, x: Path(path).write_bytes(pickle.dumps(x))
    io.load_log = io.load_truth = lambda path: pickle.loads(Path(path).read_bytes())
    sys.modules[io.__name__] = io


@register("world", "arena_circle")
@dataclass
class Circle:
    """Laps of a circle, 1 m between observations, one place per observation."""

    laps: int = 3
    alias: int = 1
    novel: float = 0.0
    drift: float = 1.0
    places: int = 50
    dim: int = 32

    def generate(self, seed):
        rng = np.random.default_rng(seed)
        dt, per_obs = 0.5, 2
        m = self.laps * self.places
        n = m * per_obs
        turn = 2 * np.pi / (self.places * per_obs)
        step = np.array([dt * np.cos(turn / 2), dt * np.sin(turn / 2), turn])
        poses, pose = [], np.zeros(3)
        for _ in range(n):
            poses.append(pose := compose(pose, step))
        obs = np.arange(per_obs - 1, n, per_obs)
        place = np.arange(m) % self.places
        look_of = rng.permutation(self.places) // self.alias
        looks = _unit(rng.normal(size=(self.places, self.dim)))
        novel = rng.random(m) < self.novel
        shown = np.where(novel[:, None], rng.normal(size=(m, self.dim)), looks[look_of[place]])
        shown = _unit(shown + 0.03 * rng.normal(size=shown.shape))
        t = dt * np.arange(1, n + 1)
        noise = {"sigma_v": 0.05 * self.drift, "sigma_omega": 0.02 * self.drift}
        log = SensorLog(
            name="circle",
            dt=dt,
            t=t,
            v=1 + rng.normal(size=n) * noise["sigma_v"],
            omega=turn / dt + rng.normal(size=n) * noise["sigma_omega"],
            obs_index=obs,
            appearance=shown.astype(np.float32),
            nominal=noise,
        )
        return log, GroundTruth("circle", t, np.array(poses), place, look_of[place], novel)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


@register("proprio", "arena_odometry")
class Odometry:
    def __init__(self, nominal):
        self.q = np.diag([nominal["sigma_v"] ** 2, 0.0, nominal["sigma_omega"] ** 2])

    def predict(self, belief, samples, dt):
        mean, cov = belief.means[0], belief.covs[0]
        for v, w in zip(samples.v, samples.omega, strict=True):
            half = w * dt / 2
            c, s = np.cos(mean[2] + half), np.sin(mean[2] + half)
            f = np.array([[1, 0, -v * dt * s], [0, 1, v * dt * c], [0, 0, 1]])
            g = dt * np.array([[c, 0, 0], [s, 0, 0], [0, 0, 1]])
            mean = mean + dt * np.array([v * c, v * s, w])
            cov = f @ cov @ f.T + g @ self.q @ g.T
        return Belief.single([*mean[:2], wrap_angle(mean[2])], cov)


@register("appearance", "arena_ratio")
class Ratio:
    def fit(self, same, different):
        self.cut = 0.5 * (np.median(same) + np.median(different))
        return self

    def log_ratio(self, similarity):
        return 10 * (np.asarray(similarity) - self.cut)


@register("decoder", "arena_top1")
class Top1:
    def __init__(self, appearance_model):
        self.model = appearance_model

    def decode(self, candidates, prior):
        if len(candidates) == 0:
            return Belief.nothing(2)
        weights = np.zeros(len(candidates))
        weights[0] = 1.0
        return Belief(candidates.poses[:, :2], candidates.covs[:, :2, :2] + np.eye(2), weights)


@register("fusion", "arena_kalman")
class Kalman:
    """``trouble`` breaks it on purpose, on the runs whose first odometry step looks ``odd``."""

    def __init__(self, trouble=None, always=False):
        self.trouble, self.always, self.calls = trouble, always, 0

    def reset(self):
        self.calls = 0

    def update(self, prior, measurement, context):
        self.calls += 1
        if self.calls == 1:
            odd = int(abs(context.odom_delta[0]) * 1e9) % 2 == 1
            self.broken = self.trouble if odd or self.always else None
        if self.calls == 30 and self.broken == "raise":
            raise RuntimeError("deliberate crash")
        if self.calls == 30 and self.broken == "die":
            os._exit(1)
        if self.calls == 30 and self.broken == "hang":
            time.sleep(60)
        if len(measurement.weights) == 0:
            return FusionResult(prior, responsibilities=np.zeros(0))
        b, p = measurement.best, prior.covs[0]
        gain = p[:, :2] @ np.linalg.inv(p[:2, :2] + measurement.covs[b])
        mean = prior.means[0] + gain @ (measurement.means[b] - prior.means[0, :2])
        cov = p - gain @ p[:2]
        return FusionResult(
            Belief.single(mean, 0.5 * (cov + cov.T)),
            responsibilities=measurement.weights,
            null_weight=0.0,
            accepted=True,
        )


FILTER = {"decoder": "arena_top1", "fusion": "arena_kalman"}


def experiment(**changes):
    """A complete experiment description that uses only fakes and the real memory."""
    return {
        "name": "fake",
        "mode": "online",
        "seeds": [1, 2, 3, 4],
        "world": {"name": "arena_circle", "laps": 3},
        "proprio": "arena_odometry",
        "appearance": "arena_ratio",
        "imports": ["arena_fakes"],
        "conditions": {"plain": {}},
        "methods": {"dead_reckoning": {}, "filter": FILTER},
        "baseline": "dead_reckoning",
        **changes,
    }


def broken(trouble, always=False):
    return {**FILTER, "fusion": {"name": "arena_kalman", "trouble": trouble, "always": always}}
