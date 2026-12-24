"""Places where the contracts let two parts disagree in silence. Ids refer to
reports/review/phase1_parts.md."""

import numpy as np
import pytest

from deadrecall import registry
from deadrecall.contracts import Belief, compose, wrap_angle
from deadrecall.registry import build, register
from deadrecall.telemetry import TelemetryWriter


def test_belief_rejects_nan_weights():
    with pytest.raises(ValueError):
        Belief(np.zeros((2, 2)), np.tile(np.eye(2), (2, 1, 1)), np.array([np.nan, 0.5]), 0.1)


@pytest.mark.parametrize("cov", [-np.eye(2), np.array([[1.0, 5.0], [0.0, 1.0]])],
                         ids=["negative", "asymmetric"])
def test_belief_rejects_a_matrix_that_is_no_covariance(cov):
    with pytest.raises(ValueError):
        Belief.single(np.zeros(2), cov)


def test_two_modules_cannot_register_the_same_name():
    source = '@register("decoder", "adversarial-twin")\nclass Twin:\n    pass'
    exec(source, {"register": register, "__name__": "first_module"})
    try:
        with pytest.raises(KeyError):
            exec(source, {"register": register, "__name__": "second_module"})
    finally:
        registry._PLUGINS.pop(("decoder", "adversarial-twin"))


def test_c4_logs_count_time_from_the_start_of_the_run():
    """The contract fixes the origin, as wheel_gyro takes the age of the gyro bias from ``t``."""
    log, _ = build("world", {"name": "fig8", "laps": 0.1}).generate(0)
    assert log.t[0] == pytest.approx(log.dt)


def test_wrap_angle_is_half_open():
    below = np.nextafter(-np.pi, -4)
    assert wrap_angle(below) < np.pi
    assert compose(np.zeros(3), np.array([0, 0, below]))[2] < np.pi


def test_telemetry_refuses_non_finite_numbers(tmp_path):
    """The run then crashes, and a crash is scored as a failure. NaN is not JSON."""
    with TelemetryWriter(tmp_path / "run.jsonl") as w, pytest.raises(ValueError, match="JSON"):
        w.step(t=0.0, estimate=[np.nan, 0, 0], cov=[], candidates=[], responsibilities=[],
               null_weight=1.0, update_cost=0.0)
