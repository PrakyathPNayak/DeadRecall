"""Logs and truth survive a round trip, in two files that cannot be confused."""

import numpy as np
import pytest

from deadrecall.contracts import SensorLog
from deadrecall.registry import build
from deadrecall.world.io import load_log, load_truth, save_log, save_truth


@pytest.fixture(scope="module")
def world():
    spec = {"name": "fig8", "laps": 1, "alias": 4, "novel": 0.1, "scene_change": 0.2,
            "kidnap_at": (0.3,)}
    return build("world", spec).generate(5)


def assert_same(a, b):
    assert vars(a).keys() == vars(b).keys()
    for k, x in vars(a).items():
        y = getattr(b, k)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)
        elif k != "extra":
            assert x == y


def test_round_trip(world, tmp_path):
    log, truth = world
    save_log(tmp_path / "run" / "log.npz", log)
    save_truth(tmp_path / "run" / "truth.npz", truth)
    assert_same(log, load_log(tmp_path / "run" / "log.npz"))
    assert_same(truth, load_truth(tmp_path / "run" / "truth.npz"))


def test_extra_arrays_round_trip(world, tmp_path):
    log = SensorLog(**{**vars(world[0]), "extra": {"accel": np.arange(6.0).reshape(2, 3)}})
    save_log(tmp_path / "a", log)
    back = load_log(tmp_path / "a")
    assert list(back.extra) == ["accel"]
    np.testing.assert_array_equal(back.extra["accel"], log.extra["accel"])


def test_files_cannot_be_confused_and_the_log_holds_only_sensor_fields(world, tmp_path):
    log, truth = world
    save_log(tmp_path / "log.npz", log)
    save_truth(tmp_path / "truth.npz", truth)
    with pytest.raises(ValueError):
        load_log(tmp_path / "truth.npz")
    with pytest.raises(ValueError):
        load_truth(tmp_path / "log.npz")
    with np.load(tmp_path / "log.npz", allow_pickle=False) as z:
        assert set(z.files) == {"meta", "t", "v", "omega", "obs_index", "appearance"}


def test_pickle_is_refused(world, tmp_path):
    log = SensorLog(**{**vars(world[0]), "extra": {"bad": np.array([{}], dtype=object)}})
    with pytest.raises(TypeError):
        save_log(tmp_path / "log.npz", log)
