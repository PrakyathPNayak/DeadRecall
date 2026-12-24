import json

import numpy as np
import pytest

from deadrecall import registry
from deadrecall.contracts import Belief, compose, inverse, wrap_angle
from deadrecall.telemetry import TelemetryWriter, read_telemetry


def test_belief_weights_must_sum_to_one_minus_null():
    eye = np.eye(2)[None]
    Belief(np.zeros((1, 2)), eye, np.array([0.7]), null_weight=0.3)
    with pytest.raises(ValueError):
        Belief(np.zeros((1, 2)), eye, np.array([1.0]), null_weight=0.3)


def test_empty_belief_is_all_null():
    b = Belief.nothing(2)
    assert b.dim == 2 and b.null_weight == 1.0 and len(b.weights) == 0


def test_belief_rejects_bad_shapes_and_nan():
    with pytest.raises(ValueError):
        Belief(np.zeros((1, 2)), np.eye(3)[None], np.ones(1))
    with pytest.raises(ValueError):
        Belief.single([np.nan, 0.0], np.eye(2))


def test_se2_inverse_and_associativity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        a, b, c = rng.uniform(-3, 3, (3, 3))
        np.testing.assert_allclose(compose(a, inverse(a)), 0, atol=1e-12)
        left, right = compose(compose(a, b), c), compose(a, compose(b, c))
        np.testing.assert_allclose(left[:2], right[:2], atol=1e-12)
        assert abs(wrap_angle(left[2] - right[2])) < 1e-12


def test_wrap_angle_range():
    w = wrap_angle(np.linspace(-20, 20, 1001))
    assert (w >= -np.pi).all() and (w < np.pi).all()


def test_registry_rejects_unknown_axis_and_name():
    with pytest.raises(KeyError):
        registry.register("nonsense", "X")
    with pytest.raises(KeyError):
        registry.build("decoder", "no-such-decoder")


def test_telemetry_round_trip_and_required_fields(tmp_path):
    path = tmp_path / "run.jsonl"
    with TelemetryWriter(path) as w:
        w.step(t=0.5, estimate=np.zeros(3), cov=np.eye(3), candidates=[], responsibilities=[],
               null_weight=np.float64(1.0), update_cost=0.0)
        with pytest.raises(ValueError):
            w.step(t=1.0)
    rows = read_telemetry(path)
    assert len(rows) == 1 and rows[0]["estimate"] == [0, 0, 0]
    json.dumps(rows)
