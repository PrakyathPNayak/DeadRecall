"""One run: what the estimator sees, what is recorded, and what is refused."""

import ast
import json
from pathlib import Path

import arena_fakes
import numpy as np
import pytest
import yaml

from deadrecall.arena import adapters, calibration, loop, oracle, run, runner, seeds
from deadrecall.arena.config import check_experiment, grid, is_extra, load_experiment, run_config
from deadrecall.arena.scoring import score_run
from deadrecall.registry import build
from deadrecall.telemetry import read_telemetry

CONFIGS = seeds.ROOT / "configs" / "experiments"


def config(method="filter", **changes):
    return run_config(check_experiment(arena_fakes.experiment(**changes)), "plain", method)


def do(path, method="filter", seed=1, **changes):
    status = runner.run_one(config(method, **changes), seed, path, source={"commit": "x"})
    assert status["state"] == "ok", status.get("traceback")
    return score_run(path)


# What the estimator can see ---------------------------------------------------------------------


def test_the_loop_module_cannot_reach_ground_truth():
    imported = set()
    for node in ast.walk(ast.parse(Path(loop.__file__).read_text())):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module)
            assert "GroundTruth" not in {a.name for a in node.names}
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
    assert {m for m in imported if m.startswith("deadrecall")} == {"deadrecall.contracts"}


@pytest.mark.parametrize("mode", ["online", "prior_map"])
def test_the_estimate_does_not_need_the_truth_file(tmp_path, mode):
    do(tmp_path, mode=mode)
    before = read_telemetry(tmp_path / "telemetry.jsonl")
    (tmp_path / "truth.npz").unlink()
    runner.estimate_run(config(mode=mode), tmp_path, tmp_path / "calibration.npz")
    after = read_telemetry(tmp_path / "telemetry.jsonl")
    for a, b in zip(before, after, strict=True):
        a.pop("step_seconds"), b.pop("step_seconds")
    assert before == after  # and the run is deterministic


def test_map_laps_are_cut_before_the_estimator_sees_the_log(tmp_path):
    full, truth = adapters.make_world({"name": "arena_circle", "laps": 4}, 1)
    do(tmp_path, mode="prior_map")
    log = adapters.load_log(tmp_path / "log.npz")
    assert len(log.t) == 300 and len(log.obs_index) == len(log.appearance) == 150
    np.testing.assert_array_equal(log.v, full.v[:300])
    np.testing.assert_array_equal(log.appearance, full.appearance[:150])
    assert log.obs_index.max() < 300
    kept = adapters.load_truth(tmp_path / "truth.npz")
    assert len(kept.poses) == 300 and len(kept.obs_place) == 150
    surveyed = oracle.load_map(tmp_path / "oracle_map.npz")
    np.testing.assert_array_equal(surveyed.poses, truth.poses[full.obs_index[150:]])
    np.testing.assert_array_equal(surveyed.appearance, full.appearance[150:])


def test_the_map_leaves_out_novel_looks_and_answers_from_the_first_query(tmp_path):
    world = {"name": "arena_circle", "laps": 3, "novel": 0.3}
    do(tmp_path, mode="prior_map", world=world)
    _, truth = adapters.make_world({**world, "laps": 4}, 1)
    surveyed = oracle.load_map(tmp_path / "oracle_map.npz")
    assert len(surveyed.ids) == (~truth.obs_novel[150:]).sum() < 50
    first = read_telemetry(tmp_path / "telemetry.jsonl")[0]
    assert first["t"] < 20 and len(first["candidates"]["ids"]) == 10
    assert min(first["candidates"]["ids"]) >= oracle.FIRST_MAP_ID and first["wrote"] is None


def test_a_map_that_misses_the_route_is_refused():
    log, truth, map_log, map_truth = oracle.make_run_world(
        {"name": "arena_circle", "laps": 1}, 1, 1
    )
    map_truth.poses[:, 0] += 50
    with pytest.raises(RuntimeError, match="repeat the route"):
        oracle.survey(log, truth, map_log, map_truth)


def test_both_modes_see_the_same_run(tmp_path):
    a = do(tmp_path / "a", "dead_reckoning", mode="online")
    b = do(tmp_path / "b", "dead_reckoning", mode="prior_map")
    assert a["world_digest"] == b["world_digest"] and a["ate"] == b["ate"] > 0


# The loop ---------------------------------------------------------------------------------------


def test_online_memory_excludes_recent_entries_and_starts_a_submap_every_10_m(tmp_path):
    do(tmp_path)
    steps = read_telemetry(tmp_path / "telemetry.jsonl")
    t = np.array([s["t"] for s in steps])
    for s in steps:
        assert all(t[i] <= s["t"] - 20 for i in s["candidates"]["ids"])
        assert s["wrote"] == s["i"]
    # 150 m of path, one observation per metre; odometry noise may move a boundary by a step.
    assert 13 <= steps[-1]["submap"] <= 15


def test_perfect_odometry_gives_no_error(tmp_path):
    s = do(tmp_path, "dead_reckoning", world={"name": "arena_circle", "laps": 3, "drift": 0.0})
    assert s["ate"] < 1e-9 and s["final_drift"] < 1e-9
    assert s["recall"] is None and s["association"] is None


def test_scores_separate_a_clear_world_from_an_ambiguous_one(tmp_path):
    clear = do(tmp_path / "clear", mode="prior_map")
    base = do(tmp_path / "base", "dead_reckoning", mode="prior_map")
    assert clear["recall"] == {"answerable": 150, "hit@1": 150, "hit@10": 150}
    assert clear["association"]["false"] == 0 and clear["ate"] < base["ate"]
    world = {"name": "arena_circle", "laps": 3, "alias": 5}
    alike = do(tmp_path / "alike", mode="prior_map", world=world)
    assert alike["association"]["false"] > 75 and alike["ate"] > base["ate"]


# Calibration ------------------------------------------------------------------------------------


def test_calibration_pairs_keep_look_alikes_in_different_and_novel_looks_out_of_same():
    world = {"name": "arena_circle", "laps": 3, "alias": 5, "novel": 0.3}
    same, different = [], []
    for seed in range(40):
        log, truth = adapters.make_world(world, seed)
        s, d = calibration.pairs(log, truth, 20.0, np.random.default_rng(seed))
        assert len(s) <= 50 and len(d) <= 75  # 150 observations, each used once per class
        same.append(s)
        different.append(d)
    same, different = np.concatenate(same), np.concatenate(different)
    assert same.min() > 0.9
    look_alikes = np.mean(different > 0.9)  # 4 of 49 other places, both looks not novel
    assert look_alikes == pytest.approx(4 / 49 * 0.7**2, abs=0.02)


def test_calibration_is_reproducible(tmp_path):
    for name in ("a", "b"):
        path = tmp_path / f"{name}.npz"
        calibration.calibrate({"name": "arena_circle", "laps": 3}, 1, [5, 6], 20.0, path)
    a = calibration.describe(tmp_path / "a.npz")
    assert a == calibration.describe(tmp_path / "b.npz")
    assert a["seeds"] == [5, 6] and 50 < a["same_pairs"] <= 100 and 75 < a["different_pairs"] <= 150


def test_a_run_records_its_calibration(tmp_path):
    do(tmp_path)
    used = json.loads((tmp_path / "status.json").read_text())["calibration"]
    assert used == calibration.describe(tmp_path / "calibration.npz")
    assert used["seeds"] == seeds.split_seeds("calibration")


# Records and refusals ---------------------------------------------------------------------------


def test_a_run_records_where_it_came_from(tmp_path):
    runner.run_one(config("dead_reckoning"), 1, tmp_path)
    s = json.loads((tmp_path / "status.json").read_text())
    assert len(s["commit"]) == 40 and isinstance(s["dirty"], bool)
    assert s["seed"] == 1 and s["config"] == config("dead_reckoning")


def test_a_run_is_never_overwritten(tmp_path):
    runner.run_one(config("dead_reckoning"), 1, tmp_path, source={})
    with pytest.raises(FileExistsError):
        runner.run_one(config("dead_reckoning"), 1, tmp_path, source={})


@pytest.fixture
def fake_splits(tmp_path, monkeypatch):
    path = tmp_path / "splits.yaml"
    path.write_text(
        "simulation: {calibration: [5, 6], tuning: {start: 1, count: 3},"
        " heldout: {start: 80, count: 2}}"
    )
    monkeypatch.setattr(seeds, "SPLITS", path)
    monkeypatch.setattr(seeds, "HELDOUT_LOG", tmp_path / "heldout.jsonl")
    return tmp_path


def test_heldout_seeds_need_a_reason_and_leave_a_log(fake_splits):
    with pytest.raises(seeds.SplitError):
        runner.run_one(config("dead_reckoning"), 80, fake_splits / "r")
    assert not (fake_splits / "r").exists() and not seeds.HELDOUT_LOG.exists()
    status = runner.run_one(
        config("dead_reckoning"), 80, fake_splits / "r", heldout_reason="test", source={}
    )
    assert status["state"] == "ok" and status["heldout_reason"] == "test"
    entry = json.loads(seeds.HELDOUT_LOG.read_text())
    assert entry["seeds"] == [80] and entry["reason"] == "test"


def test_an_experiment_with_one_heldout_or_calibration_seed_is_refused(fake_splits):
    for bad in (80, 5):
        exp = check_experiment(arena_fakes.experiment(seeds=[1, bad]))
        with pytest.raises(seeds.SplitError):
            runner.run_experiment(exp, fake_splits / "runs")
    assert not (fake_splits / "runs").exists()


def test_the_command_line_refuses_the_real_heldout_split(tmp_path, capsys):
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(arena_fakes.experiment(seeds="heldout")))
    with pytest.raises(SystemExit):
        run.main([str(path), "--out", str(tmp_path / "runs")])
    assert "held out" in capsys.readouterr().err and not (tmp_path / "runs").exists()


def area(D3, F1):
    parts = {"decoder": {"name": "D3"}, "fusion": {"name": "F1"}}
    for part, value in zip(parts.values(), (D3, F1), strict=True):
        if value is not None:
            part["area"] = value
    return parts


def test_equal_areas_are_accepted():
    methods = {"dead_reckoning": {}, "x": area(D3=5_000, F1=5_000)}
    check_experiment(arena_fakes.experiment(methods=methods))


def test_a_method_can_be_limited_to_some_conditions():
    methods = {"dead_reckoning": {}, "x": {**arena_fakes.FILTER, "conditions": ["b"]}}
    exp = check_experiment(
        arena_fakes.experiment(conditions={"a": {}, "b": {}}, methods=methods, seeds=[1])
    )
    assert grid(exp) == [("a", "dead_reckoning", 1), ("b", "dead_reckoning", 1), ("b", "x", 1)]


@pytest.mark.parametrize(
    "change",
    [
        {"mode": "both"},
        {"sedes": [1]},
        {"seeds": []},
        {"baseline": "nothing"},
        {"loop": {"kk": 3}},
        {"methods": {"dead_reckoning": {}, "x": {"decodr": "D0"}}},
        {"mode": "prior_map", "map_laps": 0},
        {"methods": {"dead_reckoning": {"extra": True}}},
        {"methods": {"dead_reckoning": {}, "x": {**arena_fakes.FILTER, "conditions": ["no"]}}},
        {"methods": {"dead_reckoning": {}, "x": area(D3=10_000, F1=20_000)}},
        {"methods": {"dead_reckoning": {}, "x": area(D3=10_000, F1=None)}},
    ],
)
def test_mistakes_in_an_experiment_file_are_errors(change):
    with pytest.raises(ValueError):
        check_experiment(arena_fakes.experiment(**change))


def test_the_gate_files_match_the_plan():
    a, b = (load_experiment(CONFIGS / f"phase1_{m}.yaml") for m in ("prior_map", "online"))
    assert a["mode"] == "prior_map" and b["mode"] == "online"
    assert a["seeds"] == b["seeds"] == list(range(1000, 1020))
    for key in ("world", "map_laps", "conditions", "memory", "proprio", "loop"):
        assert a[key] == b[key]  # so the two experiments run on the same worlds
    pilot = yaml.safe_load((seeds.ROOT / "configs" / "data" / "pilot_a.yaml").read_text())
    assert [{**a["world"], **c} for c in a["conditions"].values()] == pilot["worlds"]
    # .agent/PHASE1.md, "Settings for the gate".
    main = ["dead_reckoning", "mean", "top1", "top1_gated", "mixture_null"]
    for exp, correlation, place_prior in ((a, "none", "entry"), (b, "ci", "occupancy")):
        methods = exp["methods"]
        assert [m for m in methods if not is_extra(exp, m)] == main
        assert not any("conditions" in methods[m] or "loop" in methods[m] for m in main)
        assert {methods[m]["fusion"]["correlation"] for m in main[1:]} == {correlation}
        assert [methods[m]["fusion"]["gate"] for m in main[1:]] == [1.0, 1.0, 0.99, 0.99]
        assert methods["mean"]["decoder"] == {"name": "D1", "include_spread": False}
        assert methods["mixture_null"]["decoder"]["place_prior"] == place_prior
        k50 = methods["mixture_null_k50"]
        assert k50["loop"] == {"k": 50} and list(exp["conditions"])[2:] == k50["conditions"]
        assert {k: k50[k] for k in ("decoder", "fusion")} == methods["mixture_null"]


def test_the_gate_plugins_can_be_built():
    """Every plug-in named in the gate files exists and accepts its parameters."""
    model = build("appearance", "kde_ratio").fit(np.linspace(0.5, 1, 50), np.linspace(-1, 0.5, 50))
    for mode in ("prior_map", "online"):
        exp = load_experiment(CONFIGS / f"phase1_{mode}.yaml")
        build("memory", exp["memory"])
        for method in filter(None, exp["methods"].values()):
            build("decoder", method["decoder"], appearance_model=model)
            build("fusion", method["fusion"])
