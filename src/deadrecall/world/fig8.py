"""``fig8``: a robot driving laps of a figure-eight, with odometry noise and place descriptors.

**Path.** A lemniscate of Bernoulli, traversed at constant speed, starting at the crossing with pose
(0, 0, 0). ``size`` is the distance from the crossing to a lobe tip; one lap is 5.244 * size. Every
lap repeats the same path, places and looks exactly, with fresh descriptor noise.

**Odometry.** The noise model is written out in ``world/proprio.py``. The drift numbers were set on
the tuning seeds 1000-1019 so that the median RMS position error of dead reckoning is near 10 m,
the figure in Pilot A: it is 10.4 m there, and 9.7 m over seeds 300-599. The worst tuning seed,
1014 (36 m), is a rare draw, not a fault: its final heading error is 3.5 standard deviations.
``drift`` multiplies all four sigmas, in the simulation and in ``nominal``.

**Appearance.** The lap is cut into places about ``place_spacing`` metres long. Each place has a
*look*, a random unit vector, and an observation is that vector plus fresh Gaussian noise of
expected norm ``look_noise``, renormalised. Places are discrete by default: all of a place has
one expected descriptor and neighbouring places are unrelated. This is deliberate. If descriptors
varied smoothly with position, two places sharing a look would differ in how they blend into their
neighbours, and "alias xN" would no longer be ambiguous. ``blend`` > 0 gives the smooth version:
looks are mixed with Gaussian weights of that width in metres, so that the noise-free descriptor is
a smooth function of 2D position, and aliasing is exact only near place centres.

**Aliasing.** Looks are dealt at random in groups of ``alias`` places, then swapped until places
that share a look are at least ``min(20 m, 0.2 * lap / alias)`` apart in a straight line. The number
of places is a multiple of 40, so 1, 4, 10 and 40 give full groups; otherwise one group is smaller.

**Novelty.** With probability ``novel``, an observation is a fresh random unit vector instead.

**Off by default.** ``kidnap_at``: fractions of the run at which the robot is moved ``kidnap_dist``
metres along the path between two samples, unseen by odometry. ``scene_change``: the share of
places that get a new, unique look at the fraction ``scene_change_at`` of the run.

**Ground truth.** ``poses`` has the time index of the log; the ``obs_*`` arrays line up with
``SensorLog.obs_index``. ``obs_place`` is the nearest place, also for novel observations.
``obs_look`` is the look that was shown, and -1 for novel ones, which match nothing, not even each
other: drop ``obs_novel`` before pairing observations by look. ``events`` may hold ``kidnaps`` and
``scene_changes``; each event applies to samples with ``t > event["t"]``.

**Paired seeds.** Every source of randomness has its own stream, so one seed gives bit-identical
odometry whatever the appearance settings. A run with more laps starts with the shorter run, bit for
bit, as long as kidnapping and scene change are off (their times are fractions of the run) and
``blend`` is 0 (matrix products may round differently).

The log carries no seed, no per-seed draw and no world parameter except the datasheet sigmas.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from deadrecall.contracts import GroundTruth, SensorLog, wrap_angle
from deadrecall.registry import register

_PLACE_MULTIPLE = 40
_STREAMS = (
    "scale", "odometry", "aliasing", "looks", "look_noise", "novel_flag", "novel_look", "events"
)


@lru_cache(maxsize=4)
def _figure_eight(size: float, n: int = 40001):
    """One lap from the crossing: arc length, position (n, 2) and unwrapped heading."""
    u = np.linspace(0.5 * np.pi, 2.5 * np.pi, n)
    sin, cos = np.sin(u), np.cos(u)
    d = 1.0 + sin**2
    x, y = size * cos / d, size * sin * cos / d
    dx = -size * sin * (d + 2 * cos**2) / d**2
    dy = size * ((cos**2 - sin**2) * d - 2 * sin**2 * cos**2) / d**2
    heading = np.unwrap(np.arctan2(dy, dx))
    rate = np.hypot(dx, dy)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * (u[1] - u[0]))])
    c0, s0 = np.cos(heading[0]), np.sin(heading[0])
    return s, np.stack([c0 * x + s0 * y, -s0 * x + c0 * y], axis=1), heading - heading[0]


def _deal_looks(centres: np.ndarray, alias: int, min_sep: float, rng) -> np.ndarray:
    """Give each place a look, in groups of ``alias``, no two of a group within ``min_sep``."""
    n = len(centres)
    looks = rng.permutation(np.arange(n) // alias)
    if alias == 1:
        return looks
    near = np.linalg.norm(centres[:, None] - centres[None], axis=2) < min_sep
    np.fill_diagonal(near, False)

    def clashes(i: int, look: int) -> bool:
        return bool((near[i] & (looks == look)).any())

    for _ in range(200):
        clashing = [i for i in range(n) if clashes(i, looks[i])]
        if not clashing:
            return looks
        for i in clashing:
            if not clashes(i, looks[i]):
                continue  # fixed by an earlier swap
            for j in rng.permutation(n):
                a, b = looks[i], looks[j]
                looks[i], looks[j] = b, a
                if a != b and not clashes(i, b) and not clashes(j, a):
                    break
                looks[i], looks[j] = a, b
    raise RuntimeError(f"cannot keep {alias} aliased places {min_sep:.1f} m apart")


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


@register("world", "fig8")
@dataclass(frozen=True)
class Fig8:
    laps: float = 3
    alias: int = 1
    novel: float = 0.0
    dim: int = 64
    obs_every: int = 5
    dt: float = 0.1
    speed: float = 1.0
    drift: float = 1.0
    size: float = 120.0
    place_spacing: float = 2.0
    look_noise: float = 0.5
    blend: float = 0.0
    sigma_v: float = 0.05
    sigma_omega: float = 0.003
    sigma_bias: float = 1.5e-6
    sigma_scale: float = 0.01
    kidnap_at: tuple[float, ...] = ()
    kidnap_dist: float = 100.0
    scene_change: float = 0.0
    scene_change_at: float = 0.5

    def __post_init__(self) -> None:
        if self.alias < 1 or self.obs_every < 1:
            raise ValueError("alias and obs_every must be at least 1")
        if not (0 <= self.novel <= 1 and 0 <= self.scene_change <= 1):
            raise ValueError("novel and scene_change are shares, between 0 and 1")
        if not all(0 < f < 1 for f in self.kidnap_at):
            raise ValueError("kidnap_at holds fractions of the run, between 0 and 1")

    @property
    def nominal(self) -> dict[str, float]:
        """Datasheet noise, as ``wheel_gyro`` reads it."""
        names = ("sigma_v", "sigma_omega", "sigma_bias", "sigma_scale")
        return {k: float(getattr(self, k) * self.drift) for k in names}

    def generate(self, seed: int) -> tuple[SensorLog, GroundTruth]:
        children = np.random.SeedSequence(seed).spawn(len(_STREAMS))
        rng = {k: np.random.default_rng(c) for k, c in zip(_STREAMS, children, strict=True)}
        arc, xy, heading = _figure_eight(self.size)
        lap = arc[-1]

        def path(s):
            laps_done, s = np.divmod(s, lap)
            h = np.interp(s, arc, heading) + laps_done * heading[-1]
            return np.interp(s, arc, xy[:, 0]), np.interp(s, arc, xy[:, 1]), h

        # True motion. Sample k drives the path from end[k] - step to end[k].
        step = self.speed * self.dt
        n = round(self.laps * lap / step)
        t = np.arange(1, n + 1) * self.dt
        end = np.arange(1, n + 1) * step
        kidnaps = []
        for f in sorted(self.kidnap_at):
            k = int(f * n)
            end[k:] += self.kidnap_dist
            kidnaps.append({"t": k * self.dt, "distance": float(self.kidnap_dist)})
        x, y, h = path(end)
        poses = np.stack([x, y, wrap_angle(h)], axis=1)
        omega_true = (h - path(end - step)[2]) / self.dt

        noise = self.nominal
        scale = noise["sigma_scale"] * rng["scale"].standard_normal()
        z = rng["odometry"].standard_normal((n, 3))
        bias = noise["sigma_bias"] * np.sqrt(self.dt) * np.cumsum(z[:, 2])
        v = (1 + scale) * self.speed + noise["sigma_v"] / np.sqrt(self.dt) * z[:, 0]
        omega = omega_true + bias + noise["sigma_omega"] / np.sqrt(self.dt) * z[:, 1]

        # Places and their looks.
        n_places = _PLACE_MULTIPLE * max(1, round(lap / self.place_spacing / _PLACE_MULTIPLE))
        centres = np.stack(path((np.arange(n_places) + 0.5) * lap / n_places)[:2], axis=1)
        min_sep = min(20.0, 0.2 * lap / self.alias)
        look_before = _deal_looks(centres, self.alias, min_sep, rng["aliasing"])
        n_looks = int(look_before.max()) + 1
        changed = np.flatnonzero(rng["events"].random(n_places) < self.scene_change)
        look_after = look_before.copy()
        look_after[changed] = n_looks + np.arange(len(changed))
        prototypes = _unit(rng["looks"].standard_normal((n_looks + len(changed), self.dim)))

        # Observations.
        obs_index = np.arange(self.obs_every - 1, n, self.obs_every)
        m = len(obs_index)
        d2 = ((poses[obs_index, None, :2] - centres[None]) ** 2).sum(axis=2)
        place = np.argmin(d2, axis=1)
        t_change = self.scene_change_at * n * self.dt
        after = t[obs_index] > t_change
        look = np.where(after, look_after[place], look_before[place])
        if self.blend > 0:
            w = np.exp(-(d2 - d2.min(axis=1, keepdims=True)) / (2 * self.blend**2))
            before_after = w @ prototypes[look_before], w @ prototypes[look_after]
            clean = _unit(np.where(after[:, None], before_after[1], before_after[0]))
        else:
            clean = prototypes[look]
        jitter = rng["look_noise"].standard_normal((m, self.dim)) / np.sqrt(self.dim)
        novel = rng["novel_flag"].random(m) < self.novel
        strange = rng["novel_look"].standard_normal((m, self.dim))
        appearance = np.where(novel[:, None], strange, clean + self.look_noise * jitter)

        events = {}
        if kidnaps:
            events["kidnaps"] = kidnaps
        if len(changed):
            events["scene_changes"] = [{"t": float(t_change), "places": changed.tolist()}]
        log = SensorLog(
            name="fig8", dt=self.dt, t=t, v=v, omega=omega, obs_index=obs_index,
            appearance=_unit(appearance).astype(np.float32), nominal=noise,
        )
        truth = GroundTruth(
            name="fig8", t=t.copy(), poses=poses, obs_place=place,
            obs_look=np.where(novel, -1, look), obs_novel=novel, events=events,
        )
        return log, truth
