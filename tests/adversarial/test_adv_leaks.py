"""Can the estimator learn the truth? Files, imports, shared memory, look-ahead, descriptors, fit.

Seeds 4000 and up. The chain itself is in adv_chain.py and runs in its own process.
"""

import ast
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import ks_2samp

from deadrecall.contracts import GroundTruth, SensorLog
from deadrecall.registry import build
from deadrecall.world.io import save_log, save_truth
from deadrecall.world.proprio import dead_reckon

HERE = Path(__file__).parent
SRC = HERE.parents[1] / "src" / "deadrecall"
# Small, but with drift large enough that every plug-in set really corrects the pose.
WORLD = {"name": "fig8", "laps": 2, "size": 20.0, "alias": 4, "novel": 0.1, "place_spacing": 2.6,
         "obs_every": 15, "drift": 6.0}


def chain(folder, *mode):
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"}
    command = [sys.executable, str(HERE / "adv_chain.py"), str(folder), *mode]
    return subprocess.run(command, capture_output=True, text=True, env=env)


@pytest.fixture(scope="module")
def world():
    return build("world", WORLD).generate(4000)


def same_and_different(log, truth):
    a, p = log.appearance.astype(float), truth.obs_place
    i, j = np.triu_indices(len(a), 1)
    cos = np.clip((a @ a.T)[i, j], -1, 1)
    genuine = ~truth.obs_novel[i] & ~truth.obs_novel[j]
    return cos[(p[i] == p[j]) & genuine], cos[p[i] != p[j]]


@pytest.fixture(scope="module")
def folder(world, tmp_path_factory):
    path = tmp_path_factory.mktemp("sealed")
    save_log(path / "log.npz", world[0])
    same, different = same_and_different(*build("world", WORLD).generate(4900))
    np.savez(path / "calibration.npz", same=same, different=different)
    return path


def test_every_plugin_gives_the_same_answer_without_ground_truth(folder, world):
    save_truth(folder / "truth.npz", world[1])
    done = chain(folder, "open")
    assert done.returncode == 0, done.stderr
    (folder / "truth.npz").unlink()
    done = chain(folder, "sealed")
    assert done.returncode == 0, done.stderr
    with np.load(folder / "open.npz") as a, np.load(folder / "sealed.npz") as b:
        assert set(a.files) == set(b.files) and len(a.files) >= 11
        for name in a.files:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)
        odometry = dead_reckon(world[0]).means
        for name in a.files:  # if memory were never used, the comparison would be empty
            assert np.abs(a[name] - odometry).max() > 0.1, name


def test_the_seal_works(folder, tmp_path):
    """A seal that never fires would prove nothing."""
    code = (
        f"import sys; sys.path.insert(0, {str(HERE)!r}); import adv_chain; adv_chain.seal()\n"
        "try:\n    {}\nexcept adv_chain.Leak: sys.exit(7)"
    )
    for attempt in (
        f"open({str(tmp_path / 'truth.npz')!r})",
        "import deadrecall.world.io",
        "import deadrecall.arena",
        "from deadrecall.contracts import GroundTruth; GroundTruth()",
    ):
        done = subprocess.run([sys.executable, "-c", code.replace("{}", attempt)])
        assert done.returncode == 7, attempt


@pytest.mark.xfail(
    strict=True,
    reason="wheel_gyro lives in deadrecall.world, so building it by name imports the simulator "
    "and load_truth into the estimator process (reports/review/phase1_parts.md, L1)",
)
def test_building_the_proprio_model_does_not_load_the_simulator(folder):
    assert chain(folder, "sealed", "registry").returncode == 0


def test_the_future_does_not_change_the_past(folder, world, tmp_path):
    """Everything in the log after one observation is replaced. Earlier estimates must not move."""
    log, m = world[0], len(world[0].obs_index) * 2 // 3
    n, rng = log.obs_index[m - 1] + 1, np.random.default_rng(0)
    v, omega, seen = log.v.copy(), log.omega.copy(), log.appearance.copy()
    v[n:], omega[n:], seen[m:] = 0.3, 0.2, rng.permutation(seen[m:])
    parts = {f.name: getattr(log, f.name) for f in fields(log)}
    save_log(tmp_path / "log.npz", SensorLog(**parts | dict(v=v, omega=omega, appearance=seen)))
    (tmp_path / "calibration.npz").write_bytes((folder / "calibration.npz").read_bytes())
    for path in (folder, tmp_path):
        assert chain(path, "sealed").returncode == 0
    with np.load(folder / "sealed.npz") as a, np.load(tmp_path / "sealed.npz") as b:
        for name in a.files:
            np.testing.assert_array_equal(a[name][:m], b[name][:m], err_msg=name)
            assert not np.array_equal(a[name][m:], b[name][m:])


def test_log_and_truth_share_no_memory(world):
    log, truth = world
    mine = [getattr(log, f.name) for f in fields(log)]
    theirs = [getattr(truth, f.name) for f in fields(truth)]
    for a in (x for x in mine if isinstance(x, np.ndarray)):
        for b in (x for x in theirs if isinstance(x, np.ndarray)):
            assert not np.shares_memory(a, b)
        while a.base is not None:  # a view would carry its parent array along
            a = a.base
            assert a.size == 0 or a.shape in {np.shape(x) for x in mine}


def test_one_descriptor_alone_does_not_say_whether_it_is_novel():
    """Norm rounding, extremes and shape. Only comparison with other looks may reveal novelty."""
    found = {"norm": [], "largest": [], "kurtosis": [], "sum": [], "low bits": []}
    novel = []
    for seed in range(4000, 4004):
        log, truth = build("world", {"name": "fig8", "alias": 4, "novel": 0.5}).generate(seed)
        a = log.appearance.astype(float)
        found["norm"].append(np.linalg.norm(a, axis=1))
        found["largest"].append(np.abs(a).max(axis=1))
        found["kurtosis"].append((a**4).sum(axis=1))
        found["sum"].append(a.sum(axis=1))
        found["low bits"].append((log.appearance.view(np.uint32) & 255).mean(axis=1))
        novel.append(truth.obs_novel)
    novel = np.concatenate(novel)
    # Looks repeat, so genuine rows are not independent; the limit on the distance allows for it.
    for name, x in found.items():
        x = np.concatenate(x)
        assert ks_2samp(x[novel], x[~novel]).statistic < 0.08, name


def test_fitted_ratio_keeps_no_samples_and_ignores_their_order(world):
    same, different = same_and_different(*world)
    rng = np.random.default_rng(0)
    a = build("appearance", "kde_ratio").fit(same, different)
    b = build("appearance", "kde_ratio").fit(rng.permutation(same), rng.permutation(different))
    x = np.linspace(-1, 1, 5001)
    np.testing.assert_allclose(a.log_ratio(x), b.log_ratio(x), atol=1e-9)
    for name, value in vars(a).items():
        assert np.size(value) <= a.bins, name
        for sample in (same, different):
            assert not (isinstance(value, np.ndarray) and np.shares_memory(value, sample)), name


# Static scan. tests/contracts/test_isolation.py misses attribute access (contracts.GroundTruth),
# ``from deadrecall import world``, strings given to importlib or build, and world/proprio.py.

ESTIMATOR = sorted([*SRC.glob("memory/**/*.py"), *SRC.glob("estimation/**/*.py"),
                    SRC / "world/proprio.py"])
TRUTH_FIELDS = {f.name for f in fields(GroundTruth)} - {f.name for f in fields(SensorLog)}
FORBIDDEN = {"GroundTruth", "load_truth", "save_truth", "fig8", "Fig8"} | (
    TRUTH_FIELDS - {"poses", "events"}  # "poses" is also a field of Candidates
)


def violations(source, allow_world=False):
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module}.{a.name}" for a in node.names] + [a.name for a in node.names]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            names = [node.value] if len(node.value) < 60 else []  # not docstrings
        else:
            continue
        for name in names:
            package = name.startswith(("deadrecall.world", "deadrecall.arena"))
            axis = isinstance(node, ast.Constant) and name in ("world", "arena")
            if name in FORBIDDEN or ((package or axis) and not allow_world):
                found.append((node.lineno, name))
    return found


@pytest.mark.parametrize("path", ESTIMATOR, ids=lambda p: str(p.relative_to(SRC)))
def test_no_route_to_ground_truth_in_estimator_source(path):
    assert violations(path.read_text()) == []


@pytest.mark.parametrize("source", [
    "import deadrecall.contracts as c\nc.GroundTruth",
    "from deadrecall import world\nworld.io.load_truth('x')",
    "from deadrecall.registry import build\nbuild('world', 'x')",
    "import importlib\nimportlib.import_module('deadrecall.world.io')",
    "def f(x):\n    return x.obs_place",
])
def test_the_scan_catches_the_usual_ways_round(source):
    assert violations(source)
