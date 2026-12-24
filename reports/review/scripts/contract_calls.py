"""C4 and C8 by direct calls: uv run python reports/review/scripts/contract_calls.py"""
import numpy as np
from deadrecall.contracts import Belief, Candidates, ProprioSamples, StepContext
from deadrecall.registry import build

log, _ = build("world", {"name": "fig8", "laps": 1}).generate(4000)
model = build("proprio", {"name": "wheel_gyro", "nominal": log.nominal})
for origin in (0.0, 1.3e9):
    p = model.predict(Belief.single(np.zeros(3), np.zeros((3, 3))),
                      ProprioSamples(log.t + origin, log.v, log.omega), log.dt)
    print(f"C4: one lap, time origin {origin:.0e} s: heading sd {np.sqrt(p.covs[0, 2, 2]):.3f} rad")

c = Candidates(np.arange(1), np.ones(1), np.ones(1), np.zeros((1, 3)), np.eye(3)[None], np.zeros(1, int), np.zeros(1), 1)
context = StepContext(0.0, c, 0, {}, np.zeros(3), np.eye(3))
sure = Belief.single(np.zeros(3), 0.1 * np.eye(3))
fix = Belief(np.zeros((1, 2)), 2 * np.eye(2)[None], np.array([0.999]), 0.001)
r = build("fusion", {"name": "F0", "correlation": "ci"}).update(sure, fix, context)
print(f"C8: F0, intersection keeps the prior: accepted {r.accepted}, null_weight {r.null_weight}")
vague = Belief.single(np.zeros(3), 50 * np.eye(3))
doubt = Belief(np.array([[25.0, 0]]), 2 * np.eye(2)[None], np.array([1e-6]), 1 - 1e-6)
r = build("fusion", {"name": "F1", "correlation": "none", "gate": 1.0}).update(vague, doubt, context)
print(f"C8: F1, null has almost everything: accepted {r.accepted}, null_weight {r.null_weight:.7f}")
