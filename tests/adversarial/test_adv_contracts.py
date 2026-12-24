"""Places where the contracts let two parts disagree in silence. Ids refer to
reports/review/phase1_parts.md. An xfail is a real problem that is not fixed yet."""

import json

import numpy as np
import pytest

from deadrecall import registry
from deadrecall.contracts import Belief, ProprioSamples, compose, wrap_angle
from deadrecall.registry import build, register
from deadrecall.telemetry import TelemetryWriter


def todo(id, reason):
    return pytest.mark.xfail(strict=True, reason=f"{id}: {reason}")


@todo("C1", "comparisons with NaN are False, so the weight checks let it through")
def test_belief_rejects_nan_weights():
    with pytest.raises(ValueError):
        Belief(np.zeros((2, 2)), np.tile(np.eye(2), (2, 1, 1)), np.array([np.nan, 0.5]), 0.1)


@todo("C2", "covariances are checked for shape and finiteness only")
@pytest.mark.parametrize("cov", [-np.eye(2), np.array([[1.0, 5.0], [0.0, 1.0]])],
                         ids=["negative", "asymmetric"])
def test_belief_rejects_a_matrix_that_is_no_covariance(cov):
    with pytest.raises(ValueError):
        Belief.single(np.zeros(2), cov)


@todo("C3", "register compares __qualname__ without the module, so the later import wins")
def test_two_modules_cannot_register_the_same_name():
    source = '@register("decoder", "adversarial-twin")\nclass Twin:\n    pass'
    exec(source, {"register": register, "__name__": "first_module"})
    try:
        with pytest.raises(KeyError):
            exec(source, {"register": register, "__name__": "second_module"})
    finally:
        registry._PLUGINS.pop(("decoder", "adversarial-twin"))


@todo("C4", "wheel_gyro reads the bias age from ProprioSamples.t; the contract gives t no origin")
def test_dead_reckoning_covariance_does_not_depend_on_the_clock():
    """NCLT stamps are Unix time. The same motion must have the same uncertainty."""
    model = build("proprio", {"name": "wheel_gyro", "sigma_v": 0.05, "sigma_omega": 0.003,
                              "sigma_bias": 1.5e-6})
    n = 6000
    t, v, omega = 0.1 * np.arange(1, n + 1), np.ones(n), np.zeros(n)
    start = Belief.single(np.zeros(3), np.zeros((3, 3)))
    a, b = (model.predict(start, ProprioSamples(t + origin, v, omega), 0.1).covs[0]
            for origin in (0.0, 1.3e9))
    np.testing.assert_allclose(np.sqrt(np.diag(a)), np.sqrt(np.diag(b)), rtol=0.05)


@todo("C7", "just below -pi, the remainder rounds up to 2 pi and the result is +pi")
def test_wrap_angle_is_half_open():
    below = np.nextafter(-np.pi, -4)
    assert wrap_angle(below) < np.pi
    assert compose(np.zeros(3), np.array([0, 0, below]))[2] < np.pi


@todo("C6", "json.dumps writes NaN and Infinity, which are not JSON")
def test_telemetry_refuses_or_encodes_non_finite_numbers(tmp_path):
    def strict(token):
        raise ValueError(token)

    path = tmp_path / "run.jsonl"
    with TelemetryWriter(path) as w:
        w.step(t=0.0, estimate=[np.nan, 0, 0], cov=[], candidates=[], responsibilities=[],
               null_weight=1.0, update_cost=0.0)
    json.loads(path.read_text(), parse_constant=strict)
