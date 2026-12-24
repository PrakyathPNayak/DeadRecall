"""A robot driving laps of a circle, with a memory it writes from its own drifting estimate.

The association is always right and the filter's process noise is the true one, so if the filter
becomes overconfident the only possible cause is correlation between memory and pose.
"""

import numpy as np
from estimation_toys import make_context
from scipy.stats import chi2

from deadrecall.contracts import Belief, Candidates, wrap_angle
from deadrecall.registry import build

RADIUS, PER_LAP, LAPS = 15.0, 40, 4
SIGMA_STEP, SIGMA_TURN = 0.10, 0.02  # per step: metres (each axis) and radians
SIGMA_PLACE = 0.5  # the robot passes near the old place, not over it


def run(seed, correlation, memory="online", rule="F1", **params):
    """NEES (3 states), position NEES and position error at the end of every lap."""
    rng = np.random.default_rng(seed)
    fusion = build("fusion", {"name": rule, "gate": 1.0, "correlation": correlation or "none",
                              **params})
    step, turn = 2 * RADIUS * np.sin(np.pi / PER_LAP), 2 * np.pi / PER_LAP
    q = np.diag([SIGMA_STEP**2, SIGMA_STEP**2, SIGMA_TURN**2])
    truth, mean, cov = np.zeros(3), np.zeros(3), np.eye(3) * 1e-8
    entries, rows, accepted, asked = [], [], 0, 0
    for i in range(LAPS * PER_LAP):
        noise = rng.normal(size=3) * np.sqrt(np.diag(q))
        # The true path closes exactly every lap; odometry sees each move plus noise.
        move = np.array([step * np.cos(turn / 2), step * np.sin(turn / 2), turn])
        truth = _advance(truth, move)
        odom = move + noise
        mean, cov = _predict(mean, cov, odom, q)

        jitter = rng.normal(size=2) * SIGMA_PLACE
        if correlation is not None and i >= PER_LAP:
            stored, stored_cov = entries[i - PER_LAP]
            if memory == "true":
                stored, stored_cov = truth[:2], np.zeros((2, 2))
            z = Belief.single(stored + jitter, stored_cov + np.eye(2) * SIGMA_PLACE**2)
            out = fusion.update(Belief.single(mean, cov), z, make_context())
            mean, cov = out.posterior.means[0], out.posterior.covs[0]
            asked, accepted = asked + 1, accepted + out.accepted
        entries.append((mean[:2].copy(), cov[:2, :2].copy()))

        if (i + 1) % PER_LAP == 0:
            e = mean - truth
            e[2] = wrap_angle(e[2])
            rows.append([e @ np.linalg.solve(cov, e),
                         e[:2] @ np.linalg.solve(cov[:2, :2], e[:2]), np.hypot(*e[:2])])
    return np.array(rows), accepted / max(asked, 1)


def _advance(pose, move):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.array([pose[0] + c * move[0] - s * move[1], pose[1] + s * move[0] + c * move[1],
                     wrap_angle(pose[2] + move[2])])


def _predict(mean, cov, odom, q):
    c, s = np.cos(mean[2]), np.sin(mean[2])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    f = np.eye(3)
    f[:2, 2] = [-s * odom[0] - c * odom[1], c * odom[0] - s * odom[1]]
    cov = f @ cov @ f.T + rot @ q @ rot.T
    return _advance(mean, odom), 0.5 * (cov + cov.T)


def _looks(rng, places, alias, dim=64):
    looks = rng.normal(size=(places // alias, dim))
    return looks[rng.permutation(np.arange(places) % (places // alias))]


def _see(looks, rng, noise=0.32):
    """Unit descriptors with fresh noise; ``looks`` rows have a norm near sqrt(dim)."""
    seen = looks + rng.normal(size=looks.shape) * noise
    return seen / np.linalg.norm(seen, axis=-1, keepdims=True)


def fit_appearance(alias, places=160):
    rng = np.random.default_rng(900)
    looks = _looks(rng, places, alias)
    same = [np.sum(_see(looks, rng) * _see(looks, rng), axis=1) for _ in range(10)]
    pairs = _see(looks, rng) @ _see(looks, rng).T
    different = pairs[~np.eye(places, dtype=bool)]
    return build("appearance", "kde_ratio").fit(np.concatenate(same), different)


def aliased_run(seed, model, decoder, fusion, alias, novel=0.1, places=160, laps=2, radius=50.0,
                looks_per_place=1, trace=None):
    """The whole chain on a larger loop. Returns the position RMSE of every lap.

    ``decoder=None`` is dead reckoning. The noise does not depend on the decoder. The heaviest
    component is the estimate, as in the arena. ``looks_per_place`` > 1 observes each place several
    times in passing. ``trace`` collects at every step the largest weight, the error, and the NEES
    of the position under the whole belief's second moment, which is what the arena scores.
    """
    rng = np.random.default_rng(seed)
    looks = _looks(rng, places, alias)
    steps = places * looks_per_place
    step, turn = 2 * radius * np.sin(np.pi / steps), 2 * np.pi / steps
    move = np.array([step * np.cos(turn / 2), step * np.sin(turn / 2), turn])
    sigma = np.array([0.10, 0.10, 0.015]) / np.sqrt(looks_per_place)
    if decoder is not None:
        decoder = build("decoder", decoder, appearance_model=model)
        fusion = build("fusion", fusion)
    truth, belief = np.zeros(3), Belief.single(np.zeros(3), np.eye(3) * 1e-8)
    seen, poses, covs, errors = [], [], [], []
    for i in range(laps * steps):
        truth = _advance(truth, move)
        odom = move + rng.normal(size=3) * sigma
        ahead = [_predict(m, p, odom, np.diag(sigma**2))
                 for m, p in zip(belief.means, belief.covs, strict=True)]
        belief = Belief(*map(np.array, zip(*ahead, strict=True)), belief.weights)
        look = _see(looks[i // looks_per_place % places], rng)
        nothing = _see(rng.normal(size=look.shape), rng)
        look = nothing if rng.random() < novel else look
        n = i - 20 * looks_per_place  # never the last 40 m
        if decoder is not None and n > 0:
            similarity = np.array(seen[:n]) @ look
            top = np.argsort(-similarity)[:10]
            c = Candidates(
                ids=top, scores=similarity[top], similarity=np.clip(similarity[top], -1, 1),
                poses=np.array(poses)[top], covs=np.array(covs)[top],
                submap_ids=np.zeros(len(top), int), written_at=top.astype(float), n_searched=n,
            )
            context = make_context(c, moved=np.hypot(*odom[:2]))
            belief = fusion.update(belief, decoder.decode(c, belief), context).posterior
        mean, cov = belief.means[belief.best], belief.covs[belief.best]
        seen.append(look)
        poses.append(mean)
        covs.append(cov)
        errors.append(np.sum((mean - truth)[:2] ** 2))
        if trace is not None:
            off = (belief.means - mean)[:, :2]
            whole = np.einsum("h,hij->ij", belief.weights, belief.covs[:, :2, :2])
            whole += np.einsum("h,hi,hj->ij", belief.weights, off, off)
            e = (mean - truth)[:2]
            trace.append((belief.weights.max(), np.sqrt(errors[-1]), e @ np.linalg.solve(whole, e)))
    return np.sqrt(np.reshape(errors, (laps, steps)).mean(1))


def study(seeds, correlation, **kw):
    """Per lap: mean NEES / 3, share of seeds inside the 95% ellipse, position RMSE."""
    results = [run(s, correlation, **kw) for s in seeds]
    r = np.array([x[0] for x in results])  # (seeds, laps, 3)
    return {
        "nees": r[:, :, 0].mean(0) / 3,
        "cover": (r[:, :, 0] < chi2.ppf(0.95, 3)).mean(0),
        "pos_cover": (r[:, :, 1] < chi2.ppf(0.95, 2)).mean(0),
        "rmse": np.sqrt((r[:, :, 2] ** 2).mean(0)),
        "accepted": float(np.mean([x[1] for x in results])),
    }
