"""Shared interfaces. Owned by the lead; ask before changing (PROJECT.md section 8).

Conventions
-----------
* Units: metres, radians, seconds. Headings are wrapped to [-pi, pi).
* A pose is ``(x, y, theta)`` in the world frame: heading is measured from +x, anticlockwise.
* State beliefs have D = 3. A retrieval measurement has D = 2 (position only) unless the
  descriptor also yields a heading, in which case D = 3. Fusion rules must accept both.
* Position-only code uses ``means[:, :2]`` and ``covs[:, :2, :2]``.
* Time counts from the start of the run: the first sample of a log is at ``t = dt``. Loaders must
  subtract any epoch, because the gyro bias variance depends on the age of the run.
* A covariance of a pose is in the world frame, for the error ``estimate - truth`` with the heading
  wrapped.
* The world frame is the first pose of the run: every estimator starts at ``(0, 0, 0)``.
* Nothing in this module, or in memory/ or estimation/, may import or read ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

WEIGHT_TOL = 1e-6


def wrap_angle(a):
    """Wrap an angle, or an array of angles, to [-pi, pi)."""
    w = (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi
    return np.where(w >= np.pi, -np.pi, w)[()]  # just below -pi the remainder rounds up to 2 pi


def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SE(2) product a * b: pose ``b``, given in the frame of ``a``, in a's parent frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array(
        [a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap_angle(a[2] + b[2])]
    )


def inverse(a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap_angle(-a[2])])


@dataclass(frozen=True)
class Belief:
    """A pose estimate, possibly multi-modal. ``weights`` sum to ``1 - null_weight``."""

    means: np.ndarray  # (H, D)
    covs: np.ndarray  # (H, D, D)
    weights: np.ndarray  # (H,)
    null_weight: float = 0.0

    def __post_init__(self) -> None:
        h = self.means.shape[0]
        if self.means.ndim != 2:
            raise ValueError(f"means must be (H, D), got {self.means.shape}")
        d = self.means.shape[1]
        if self.covs.shape != (h, d, d) or self.weights.shape != (h,):
            raise ValueError(f"shape mismatch: {self.means.shape} {self.covs.shape}")
        if not (np.isfinite(self.means).all() and np.isfinite(self.covs).all()):
            raise ValueError("non-finite belief")
        if not np.isfinite(self.weights).all():
            raise ValueError("non-finite weights")
        if h:
            slack = 1e-9 * max(1.0, float(np.abs(self.covs).max()))
            if np.abs(self.covs - np.swapaxes(self.covs, 1, 2)).max() > slack:
                raise ValueError("covariances must be symmetric")
            if np.linalg.eigvalsh(self.covs).min() < -slack:
                raise ValueError("covariances must be positive semidefinite")
        if (self.weights < -WEIGHT_TOL).any() or not -WEIGHT_TOL <= self.null_weight <= 1 + 1e-6:
            raise ValueError("weights must be non-negative")
        if abs(float(self.weights.sum()) + self.null_weight - 1.0) > WEIGHT_TOL * max(h, 1):
            raise ValueError("weights and null_weight must sum to 1")

    @classmethod
    def single(cls, mean, cov) -> Belief:
        mean, cov = np.asarray(mean, float), np.asarray(cov, float)
        return cls(mean[None], cov[None], np.ones(1))

    @classmethod
    def nothing(cls, dim: int) -> Belief:
        """The measurement that says "none of these": no components, all mass on null."""
        return cls(np.zeros((0, dim)), np.zeros((0, dim, dim)), np.zeros(0), 1.0)

    @property
    def dim(self) -> int:
        return self.means.shape[1]

    @property
    def best(self) -> int:
        """Index of the heaviest component. Undefined for an empty belief."""
        return int(np.argmax(self.weights))


@dataclass(frozen=True)
class ProprioSamples:
    """One batch of proprioception, between two estimator steps."""

    t: np.ndarray  # (S,) end time of each sample
    v: np.ndarray  # (S,) measured forward speed, m/s
    omega: np.ndarray  # (S,) measured yaw rate, rad/s
    extra: dict[str, np.ndarray] = field(default_factory=dict)  # raw IMU etc. for W1


@dataclass(frozen=True)
class Observation:
    t: float
    appearance: np.ndarray  # unit norm


@dataclass(frozen=True)
class SensorLog:
    """Everything the estimator may see. Ground truth is a different type in a different file."""

    name: str
    dt: float
    t: np.ndarray  # (N,) sample k covers (t[k] - dt, t[k]]
    v: np.ndarray  # (N,)
    omega: np.ndarray  # (N,)
    obs_index: np.ndarray  # (M,) index into t of each observation
    appearance: np.ndarray  # (M, A) float32, unit norm rows
    nominal: dict[str, float]  # datasheet noise the estimator may assume; not the true draw
    extra: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class GroundTruth:
    """Only world/ writes this and only arena/ scoring code reads it."""

    name: str
    t: np.ndarray  # (N,)
    poses: np.ndarray  # (N, 3), first pose is (0, 0, 0) up to one sample of motion
    obs_place: np.ndarray  # (M,) physical place id, -1 where not defined
    obs_look: np.ndarray  # (M,) appearance group id; aliased places share it
    obs_novel: np.ndarray  # (M,) bool, descriptor matches nothing
    events: dict[str, Any] = field(default_factory=dict)  # kidnaps, scene changes


@dataclass
class MemoryEntry:
    id: int
    appearance: np.ndarray  # unit norm
    submap_id: int
    pose_in_submap: np.ndarray  # (3,)
    cov: np.ndarray  # (3, 3) world-frame covariance when written
    written_at: float
    evidence: dict[str, Any] = field(default_factory=dict)  # provenance (section 3.4, trap 2)


@dataclass(frozen=True)
class Candidates:
    """K retrieved entries, best score first. K may be less than k, or zero."""

    ids: np.ndarray  # (K,) int64
    scores: np.ndarray  # (K,) ranking score of the key that was used
    similarity: np.ndarray  # (K,) raw appearance cosine, whatever the key
    poses: np.ndarray  # (K, 3) CURRENT world-frame poses, submap corrections applied
    covs: np.ndarray  # (K, 3, 3)
    submap_ids: np.ndarray  # (K,) int64
    written_at: np.ndarray  # (K,)
    n_searched: int = 0  # entries eligible for this query

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class UpdateStats:
    """Cost of one correction. ``seconds`` covers index work only."""

    n_submaps: int = 0
    n_moved: int = 0
    n_reindexed: int = 0
    rebuilt: bool = False
    seconds: float = 0.0


@dataclass(frozen=True)
class StepContext:
    """What a fusion rule may use besides the two beliefs."""

    t: float
    candidates: Candidates
    submap_id: int  # submap being written now
    submap_poses: dict[int, np.ndarray]  # current world pose of every submap
    odom_delta: np.ndarray  # (3,) dead-reckoned motion since the previous update
    odom_cov: np.ndarray  # (3, 3) covariance of odom_delta, in its own start frame


@dataclass(frozen=True)
class FusionResult:
    posterior: Belief
    submap_corrections: dict[int, np.ndarray] = field(default_factory=dict)  # new WORLD poses
    responsibilities: np.ndarray = field(default_factory=lambda: np.zeros(0))  # per candidate
    null_weight: float = 1.0  # posterior probability that no candidate is right
    accepted: bool = False  # the measurement changed the posterior
    info: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ProprioModel(Protocol):
    def predict(self, belief: Belief, samples: ProprioSamples, dt: float) -> Belief: ...


@runtime_checkable
class AppearanceModel(Protocol):
    """Calibrated density ratio p(similarity | same place) / p(similarity | different place)."""

    def fit(self, same: np.ndarray, different: np.ndarray) -> AppearanceModel: ...

    def log_ratio(self, similarity: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Memory(Protocol):
    def write(self, entry: MemoryEntry) -> None: ...

    def query(
        self, appearance: np.ndarray, prior: Belief, k: int, exclude_after: float
    ) -> Candidates:
        """Never returns entries with ``written_at > exclude_after``."""
        ...

    def apply_corrections(self, submap_poses: dict[int, np.ndarray]) -> UpdateStats:
        """Set the world pose of the given submaps. Unknown ids create a submap."""
        ...

    def __len__(self) -> int: ...


@runtime_checkable
class Decoder(Protocol):
    def decode(self, candidates: Candidates, prior: Belief) -> Belief:
        """Position measurement. Must not multiply in the prior: fusion does that."""
        ...


@runtime_checkable
class Fusion(Protocol):
    def update(self, prior: Belief, measurement: Belief, context: StepContext) -> FusionResult: ...

    def reset(self) -> None: ...
