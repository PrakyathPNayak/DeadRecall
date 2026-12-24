"""The real world, memory and estimator together, on a small figure-eight. Not a result."""

import numpy as np
import pytest

from deadrecall.arena import adapters, runner
from deadrecall.arena.config import load_experiment, run_config
from deadrecall.arena.scoring import score_run
from deadrecall.arena.seeds import ROOT
from deadrecall.telemetry import read_telemetry
from deadrecall.world.proprio import dead_reckon

WORLD = {"size": 15.0, "obs_every": 10, "place_spacing": 1.0, "drift": 3.0}


@pytest.fixture(scope="module", params=["prior_map", "online"])
def ran(request, tmp_path_factory):
    exp = load_experiment(ROOT / "configs" / "experiments" / f"phase1_{request.param}.yaml")
    exp["world"].update(WORLD)
    root, calibration, scores = tmp_path_factory.mktemp("runs"), None, {}
    for method in exp["methods"]:
        config = run_config(exp, "alias04_novel10", method)
        status = runner.run_one(config, 7, root / method, calibration_file=calibration, source={})
        assert status["state"] == "ok", status["traceback"]
        if config["memory"]:
            calibration = calibration or root / method / "calibration.npz"
        scores[method] = score_run(root / method)
        assert scores[method]["ok"], scores[method]["error"]
    return root, scores


def test_dead_reckoning_matches_the_world_modules_own(ran):
    root, _ = ran
    track = dead_reckon(adapters.load_log(root / "dead_reckoning" / "log.npz"))
    steps = read_telemetry(root / "dead_reckoning" / "telemetry.jsonl")
    np.testing.assert_allclose([s["estimate"] for s in steps], track.means, atol=1e-9)
    np.testing.assert_allclose([s["cov"] for s in steps], track.covs, atol=1e-6)


def test_every_method_reports_what_applies_to_it(ran):
    _, scores = ran
    assert len({s["world_digest"] for s in scores.values()}) == 1
    for method, s in scores.items():
        if method == "dead_reckoning":
            assert s["recall"] is None
            continue
        assert s["recall"]["answerable"] > 0
        if method.startswith("mean"):
            assert s["association"] is None  # D1 trusts no single entry
        else:
            assert s["association"]["associations"] > 0
