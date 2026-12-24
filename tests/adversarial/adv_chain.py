"""The estimator chain as a program that cannot reach ground truth. Run by test_adv_leaks.py.

    python adv_chain.py <folder> <open|sealed> [registry]

Reads ``log.npz`` and ``calibration.npz``, writes ``<mode>.npz`` with one trajectory per set of
plug-ins. In ``sealed`` mode these raise: opening any file with "truth" in its name, making a
``GroundTruth``, and importing the simulator, the truth loader or the arena.
"""

import importlib.abc
import json
import sys
from pathlib import Path

SEALED = ("deadrecall.world.fig8", "deadrecall.world.io", "deadrecall.arena")


class Leak(RuntimeError):
    pass


class _Seal(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.startswith(SEALED):
            raise Leak(f"estimator process imported {name}")


def _no_truth_files(event, args):
    if event == "open" and "truth" in str(args[0]).lower():
        raise Leak(f"estimator process opened {args[0]}")


def seal():
    sys.meta_path.insert(0, _Seal())
    sys.addaudithook(_no_truth_files)
    import deadrecall.contracts as contracts

    class GroundTruth:
        def __init__(self, *_, **__):
            raise Leak("estimator process made a GroundTruth")

    contracts.GroundTruth = GroundTruth


def estimate(log, nominal, dt, model, key, decoder, fusion, k=10, exclude=20.0):
    """Predict, query, decode, fuse, write: the loop in PHASE1.md. Returns (M, 3) poses."""
    import numpy as np

    from deadrecall.contracts import Belief, MemoryEntry, ProprioSamples, StepContext
    from deadrecall.registry import build
    from deadrecall.world.proprio import WheelGyro

    proprio = WheelGyro(nominal)
    memory = build("memory", {"name": "standard", "key": key})
    memory.apply_corrections({0: np.zeros(3)})
    decode = build("decoder", decoder, appearance_model=model).decode
    update = build("fusion", {"name": fusion, "correlation": "none"}).update
    belief, done, out = Belief.single(np.zeros(3), 1e-9 * np.eye(3)), 0, []
    for i, stop in enumerate(log["obs_index"] + 1):
        cut = slice(done, stop)
        samples = ProprioSamples(log["t"][cut], log["v"][cut], log["omega"][cut])
        belief, done, t = proprio.predict(belief, samples, dt), stop, float(log["t"][stop - 1])
        found = memory.query(log["appearance"][i], belief, k, t - exclude)
        assert (found.written_at <= t - exclude).all()
        moved = proprio.predict(Belief.single(np.zeros(3), np.zeros((3, 3))), samples, dt)
        context = StepContext(t, found, 0, {0: np.zeros(3)}, moved.means[0], moved.covs[0])
        belief = update(belief, decode(found, belief), context).posterior
        pose, cov = belief.means[belief.best], belief.covs[belief.best]
        memory.write(MemoryEntry(i, log["appearance"][i], 0, pose, cov, t))
        out.append(pose)
    return np.array(out)


def main(folder, mode, via_registry=False):
    if mode == "sealed":
        seal()
    import numpy as np

    from deadrecall.registry import available, build

    if via_registry:
        build("proprio", {"name": "wheel_gyro", "sigma_v": 1, "sigma_omega": 1, "sigma_bias": 1})
        return
    with np.load(folder / "log.npz") as f:
        log = {k: f[k] for k in f.files}
    meta = json.loads(str(log.pop("meta")))
    with np.load(folder / "calibration.npz") as f:
        model = build("appearance", "kde_ratio").fit(f["same"], f["different"])
    runs = {f"{key}-D3-F1": (key, "D3", "F1") for key in available("key")}
    runs |= {f"K0-{d}-{f}": ("K0", d, f) for d in available("decoder") for f in available("fusion")}
    result = {n: estimate(log, meta["nominal"], meta["dt"], model, *r) for n, r in runs.items()}
    np.savez(folder / f"{mode}.npz", **result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], len(sys.argv) > 3)
