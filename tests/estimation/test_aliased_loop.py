"""The whole chain on a loop where ten places share a look and memory starts empty.

On the first lap nothing has been seen before, but look-alikes are already in memory. Believing
them is the failure to avoid. This is a regression test on a toy, not a result.

It checks medians only. The tail is not solved: on lap 2 of these seeds the worst D3 + F1 run with
covariance intersection is about 64 m off, against 29 m for dead reckoning.
"""

import numpy as np
from drift_toy import aliased_run, fit_appearance

SEEDS, ALIAS = range(600, 612), 10


def test_mixture_beats_top_one_and_the_mean_and_survives_the_first_lap():
    model = fit_appearance(ALIAS)

    def median(decoder, fusion=None):
        return np.median([aliased_run(s, model, decoder, fusion, ALIAS) for s in SEEDS], axis=0)

    dead_reckoning = median(None)
    d3 = median("D3", "F1")
    assert d3[0] < 1.2 * dead_reckoning[0]
    assert d3[1] < 0.9 * dead_reckoning[1]
    ungated = {"name": "F0", "gate": 1.0}
    for bold in ("D0", {"name": "D1", "include_spread": False}):
        assert median(bold, ungated)[1] > 2 * d3[1]

    trusting = median({"name": "D3", "place_prior": "entry"}, "F1")
    assert trusting[0] > 1.2 * d3[0]  # assumes it is already in the map
