"""The estimator loop. It is given a ``SensorLog``, plug-ins and settings, and nothing else.

This module must not import anything that can produce or load ground truth; a test checks that.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from deadrecall.contracts import (
    Belief,
    Decoder,
    Fusion,
    Memory,
    MemoryEntry,
    ProprioModel,
    ProprioSamples,
    SensorLog,
    StepContext,
    compose,
    inverse,
    wrap_angle,
)

START_VAR = 1e-9  # the start pose is known; not exactly zero, so it stays invertible


@dataclass
class Plugins:
    proprio: ProprioModel
    odometer: ProprioModel  # a second instance, so its state cannot disturb the first
    memory: Memory | None = None  # None means dead reckoning
    decoder: Decoder | None = None
    fusion: Fusion | None = None


@dataclass(frozen=True)
class LoopSettings:
    k: int
    exclude_recent_s: float
    submap_length_m: float
    write: bool = True  # False when the memory is a finished map
    submaps: dict[int, np.ndarray] = field(default_factory=dict)  # already in the memory


def estimate(
    log: SensorLog, plugins: Plugins, settings: LoopSettings, emit: Callable[..., None]
) -> None:
    """Predict, query, decode, fuse, correct, write; once per observation. ``emit`` logs a step.

    The entry written at observation ``i`` has id ``i``.
    """
    p, memory = plugins, plugins.memory
    belief = Belief.single(np.zeros(3), np.eye(3) * START_VAR)
    submaps = {int(s): _frozen(pose) for s, pose in settings.submaps.items()}
    submap, travelled = 0, 0.0
    if memory is not None:
        p.fusion.reset()
        if settings.write:
            submaps[submap] = _frozen(np.zeros(3))
            memory.apply_corrections({submap: submaps[submap]})

    done = 0
    for i, index in enumerate(log.obs_index.tolist()):
        clock = time.perf_counter()
        t = float(log.t[index])
        delta = Belief.single(np.zeros(3), np.zeros((3, 3)))
        if index >= done:
            new = slice(done, index + 1)
            samples = ProprioSamples(log.t[new], log.v[new], log.omega[new], _rows(log, new))
            belief = p.proprio.predict(belief, samples, log.dt)
            if memory is not None:
                delta = p.odometer.predict(delta, samples, log.dt)
            done = index + 1
        prior = belief
        if memory is None:
            pose, cov = _best(belief)
            emit(
                i=i, t=t, estimate=pose, cov=cov, candidates=None, responsibilities=[],
                null_weight=1.0, update_cost=0.0, accepted=False,
                step_seconds=time.perf_counter() - clock,
            )  # fmt: skip
            continue

        found = memory.query(log.appearance[i], prior, settings.k, t - settings.exclude_recent_s)
        measurement = p.decoder.decode(found, prior)
        context = StepContext(
            t=t,
            candidates=found,
            submap_id=submap,
            submap_poses=dict(submaps),
            odom_delta=delta.means[0],
            odom_cov=delta.covs[0],
        )
        result = p.fusion.update(prior, measurement, context)
        belief = result.posterior
        pose, cov = _best(belief)

        cost = 0.0
        if result.submap_corrections:
            submaps.update({s: _frozen(q) for s, q in result.submap_corrections.items()})
            cost = memory.apply_corrections(result.submap_corrections).seconds
        wrote = None
        if settings.write:
            travelled += float(np.hypot(*delta.means[0][:2]))
            if travelled >= settings.submap_length_m:
                submap, travelled = submap + 1, 0.0
                submaps[submap] = _frozen(pose)
                memory.apply_corrections({submap: pose})
            memory.write(
                MemoryEntry(
                    id=i,
                    appearance=log.appearance[i],
                    submap_id=submap,
                    pose_in_submap=compose(inverse(submaps[submap]), pose),
                    cov=cov,
                    written_at=t,
                    evidence={"accepted": result.accepted, "null_weight": result.null_weight},
                )
            )
            wrote = i
        emit(
            i=i,
            t=t,
            estimate=pose,
            cov=cov,
            candidates={
                "ids": found.ids,
                "similarity": np.round(found.similarity, 5),
                "poses": np.round(found.poses, 3),
            },
            measurement=_summary(measurement),
            responsibilities=np.round(result.responsibilities, 6),
            null_weight=float(result.null_weight),
            update_cost=cost,
            accepted=bool(result.accepted),
            wrote=wrote,
            submap=submap,
            step_seconds=time.perf_counter() - clock,
        )


def _rows(log: SensorLog, new: slice) -> dict[str, np.ndarray]:
    """Extra channels with one row per sample, such as a raw IMU."""
    n = len(log.t)
    return {k: v[new] for k, v in log.extra.items() if np.ndim(v) and len(v) == n}


def _frozen(pose: np.ndarray) -> np.ndarray:
    """A private read-only copy: plug-ins see submap poses at every step, but cannot change them."""
    pose = np.array(pose, float)
    pose.setflags(write=False)
    return pose


def _best(belief: Belief) -> tuple[np.ndarray, np.ndarray]:
    """The heaviest component is the reported pose. Its covariance covers the other components too:
    it is the belief's second moment about the reported pose. A filter that is torn between two
    places must not report the confidence of one of them."""
    pose = np.array(belief.means[belief.best], float)
    if len(belief.weights) == 1:
        return pose, np.array(belief.covs[belief.best], float)
    off = np.array(belief.means - pose)
    off[:, 2] = wrap_angle(off[:, 2])
    w = belief.weights / belief.weights.sum()
    cov = np.einsum("h,hij->ij", w, belief.covs) + np.einsum("h,hi,hj->ij", w, off, off)
    return pose, 0.5 * (cov + cov.T)


def _summary(measurement: Belief) -> dict:
    """The decoder's heaviest component and its null weight."""
    if len(measurement.weights) == 0:
        return {"null": measurement.null_weight}
    b = measurement.best
    return {
        "mean": np.round(measurement.means[b], 3),
        "weight": round(float(measurement.weights[b]), 6),
        "null": round(float(measurement.null_weight), 6),
    }
