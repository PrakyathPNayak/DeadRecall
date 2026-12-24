"""Metrics as pure functions of an estimate and the truth (PROJECT.md section 7).

* **Trajectory error** (``ate``) is the root mean square position error at the observation times.
  It is **not aligned** by default: the start pose is known, so any offset is a real error.
* **Failure** is a trajectory error worse than dead reckoning on the same seed. A run that crashed,
  was killed or returned a non-finite number has error ``inf``, so it is always a failure.
* A rate whose denominator is empty is ``None``, never 0.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import chi2

from deadrecall.contracts import wrap_angle


def position_errors(est: np.ndarray, truth: np.ndarray, align: str = "none") -> np.ndarray:
    """Distance in metres at each step. ``align="se2"`` first fits the best rigid motion."""
    p, q = np.asarray(est, float)[:, :2], np.asarray(truth, float)[:, :2]
    if p.shape != q.shape or len(p) == 0:
        raise ValueError(f"estimate {p.shape} and truth {q.shape} must match and not be empty")
    if align == "se2":
        a, b = p - p.mean(0), q - q.mean(0)
        angle = np.arctan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
        c, s = np.cos(angle), np.sin(angle)
        p = a @ np.array([[c, s], [-s, c]]) + q.mean(0)
    elif align != "none":
        raise ValueError(f"align must be 'none' or 'se2', got {align!r}")
    return np.hypot(*(p - q).T)


def ate(est: np.ndarray, truth: np.ndarray, align: str = "none") -> float:
    if not np.isfinite(est).all():
        return float("inf")
    return float(np.sqrt(np.mean(position_errors(est, truth, align) ** 2)))


def final_drift(est: np.ndarray, truth: np.ndarray) -> float:
    if not np.isfinite(est).all():
        return float("inf")
    return float(position_errors(est, truth)[-1])


def relative_error(est: np.ndarray, truth: np.ndarray, distance: float) -> float | None:
    """Mean translation error of the relative motion over ``distance`` metres, per metre.

    Each start step is paired with the first later step at least ``distance`` further along the
    true path. ``None`` if the path is too short.
    """
    if not np.isfinite(est).all():
        return float("inf")
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(truth[:, :2], axis=0).T))])
    # The tolerance keeps rounding in the running sum from pushing a pair one step further out.
    end = np.searchsorted(along, along + distance - 1e-9)
    start = np.flatnonzero(end < len(truth))
    if len(start) == 0:
        return None
    end = end[start]

    def motion(poses):
        d = poses[end, :2] - poses[start, :2]
        c, s = np.cos(poses[start, 2]), np.sin(poses[start, 2])
        return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], axis=1)

    return float(np.mean(np.hypot(*(motion(est) - motion(truth)).T)) / distance)


def is_failure(error: float, baseline_error: float) -> bool:
    """Worse than dead reckoning on the same seed, or no usable result at all."""
    return not np.isfinite(error) or bool(error > baseline_error)


# Consistency ------------------------------------------------------------------------------------


def nees(est: np.ndarray, covs: np.ndarray, truth: np.ndarray, dim: int = 3) -> np.ndarray:
    """Normalised estimation error squared at each step; about ``dim`` on average if honest.

    ``dim=2`` uses position only. A covariance that is not positive definite claims certainty, so
    its value is ``inf``. The first steps, before any noise has entered, are left to the caller.
    """
    e = np.array(np.asarray(est, float) - truth)
    e[:, 2] = wrap_angle(e[:, 2])
    e, covs = e[:, :dim], np.asarray(covs, float)[:, :dim, :dim]
    out = np.full(len(e), np.inf)
    sound = np.linalg.eigvalsh(covs)[:, 0] > 0
    z = np.linalg.solve(covs[sound], e[sound, :, None])[..., 0]
    out[sound] = np.sum(z * e[sound], axis=1)
    out[~(out >= 0)] = np.inf  # rounding in a covariance that is all but singular
    return out


def coverage(values: np.ndarray, dim: int, level: float = 0.95) -> float:
    """Share of steps at which the truth lies inside the filter's own ``level`` ellipse."""
    return float(np.mean(np.asarray(values) <= chi2.ppf(level, dim)))


def nees_bounds(n_runs: int, dim: int, level: float = 0.95) -> tuple[float, float]:
    """Two-sided bounds on the average NEES of ``n_runs`` independent runs at one time step."""
    tail = (1 - level) / 2
    low, high = chi2.ppf([tail, 1 - tail], n_runs * dim) / n_runs
    return float(low), float(high)


def nees_consistency(per_run: list[np.ndarray], dim: int, level: float = 0.95) -> dict:
    """Average NEES over runs at each step, against its chi-square bounds.

    Errors along one run are correlated in time, so averaging over time and using chi-square bounds
    would be wrong. Averaging over independent seeds at a fixed step is valid. Runs of different
    length are compared over the shortest.
    """
    if not per_run:
        return {"n_runs": 0, "mean": None, "inside": None, "above": None, "bounds": None}
    steps = min(len(v) for v in per_run)
    average = np.mean([v[:steps] for v in per_run], axis=0)
    low, high = nees_bounds(len(per_run), dim, level)
    ordered = np.sort(average)
    return {
        "n_runs": len(per_run),
        "mean": float(ordered[len(ordered) // 2]) / dim,  # median over steps; 1 is honest
        "inside": float(np.mean((average >= low) & (average <= high))),
        "above": float(np.mean(average > high)),  # overconfident
        "bounds": (low / dim, high / dim),
    }


# Retrieval --------------------------------------------------------------------------------------


def lookup(sorted_ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Rows of ``wanted`` in ``sorted_ids``. An id that was never written is an error."""
    if len(wanted) == 0:
        return np.zeros(0, int)
    if len(sorted_ids) == 0:
        raise KeyError("retrieved an entry that was never written")
    rows = np.minimum(np.searchsorted(sorted_ids, wanted), len(sorted_ids) - 1)
    if (sorted_ids[rows] != wanted).any():
        raise KeyError("retrieved an entry that was never written")
    return rows


def recall_counts(
    query_xy: np.ndarray,
    query_t: np.ndarray,
    query_novel: np.ndarray,
    retrieved: list[np.ndarray],
    entry_ids: np.ndarray,
    entry_xy: np.ndarray,
    entry_t: np.ndarray,
    entry_novel: np.ndarray,
    exclude_recent: float,
    ks: tuple[int, ...] = (1, 10),
    radius: float = 3.0,
) -> dict[str, int]:
    """Hits among the top k, over the queries that could have been answered.

    ``*_xy`` are **true** positions. An entry counts by where it was really written, not by the
    drifted position stored with it. A query is answerable if it is not novel and some eligible,
    non-novel entry was written within ``radius`` of it.
    """
    order = np.argsort(entry_ids)
    ids, xy = np.asarray(entry_ids)[order], np.asarray(entry_xy, float)[order].reshape(-1, 2)
    counts = {"answerable": 0, **{f"hit@{k}": 0 for k in ks}}
    usable = ~np.asarray(entry_novel, bool)
    if not usable.any():
        return counts
    t = np.asarray(entry_t, float)[usable]
    near = cKDTree(np.asarray(entry_xy, float)[usable]).query_ball_point(query_xy, radius)
    for q, found in enumerate(retrieved):
        rows = lookup(ids, np.asarray(found, int))
        if query_novel[q] or not near[q] or t[near[q]].min() > query_t[q] - exclude_recent:
            continue
        counts["answerable"] += 1
        good = np.hypot(*(xy[rows] - query_xy[q]).T) <= radius
        for k in ks:
            counts[f"hit@{k}"] += int(good[:k].any())
    return counts


def false_association_counts(
    query_xy: np.ndarray, chosen_xy: list[np.ndarray | None], radius: float = 3.0
) -> dict[str, int]:
    """``chosen_xy`` holds the true position of the entry each accepted update trusted most.

    ``None`` means that no single entry was trusted: no update, or null was the likelier answer.
    """
    made = [(q, c) for q, c in zip(query_xy, chosen_xy, strict=True) if c is not None]
    wrong = sum(int(np.hypot(*(np.asarray(q) - c)) > radius) for q, c in made)
    return {"associations": len(made), "false": wrong}


def rate(count: int, total: int) -> float | None:
    return count / total if total else None
