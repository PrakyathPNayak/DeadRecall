"""The whole chain on a loop where ten places share a look and memory starts empty.

On the first lap nothing has been seen before, but look-alikes are already in memory. Believing
them is the failure to avoid. This is a regression test on a toy, not a result.

It checks medians only. The tail is not solved: on lap 2 of these seeds the worst D3 + F1 run with
covariance intersection is about 64 m off, against 29 m for dead reckoning.
"""

from functools import cache

import numpy as np
import pytest
from drift_toy import aliased_run, fit_appearance

SEEDS, ALIAS = range(600, 612), 10
UNGATED = {"name": "F0", "gate": 1.0}
SETUPS = {
    "dead reckoning": (None, None),
    "D3": ("D3", "F1"),
    "D3 entry": ({"name": "D3", "place_prior": "entry"}, "F1"),
    "D0": ("D0", UNGATED),
    "D1": ({"name": "D1", "include_spread": False}, UNGATED),
}


@cache
def median(setup):
    """Median RMSE per lap. Cached, so tests that share a worker do not repeat a setup."""
    decoder, fusion = SETUPS[setup]
    model = fit_appearance(ALIAS)
    return np.median([aliased_run(s, model, decoder, fusion, ALIAS) for s in SEEDS], axis=0)


def test_mixture_survives_the_first_lap_and_then_beats_dead_reckoning():
    d3, dead_reckoning = median("D3"), median("dead reckoning")
    assert d3[0] < 1.2 * dead_reckoning[0]
    assert d3[1] < 0.9 * dead_reckoning[1]


@pytest.mark.parametrize("bold", ["D0", "D1"])
def test_mixture_beats_ungated_top_one_and_mean(bold):
    assert median(bold)[1] > 2 * median("D3")[1]


def test_entry_prior_is_fooled_on_the_first_lap():
    """It assumes the robot is already in the map."""
    assert median("D3 entry")[0] > 1.2 * median("D3")[0]
