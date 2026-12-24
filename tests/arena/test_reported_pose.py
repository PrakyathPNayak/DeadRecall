import numpy as np

from deadrecall.arena.loop import _best
from deadrecall.contracts import Belief


def test_one_component_is_reported_as_it_is():
    cov = np.diag([1.0, 2.0, 0.1])
    pose, reported = _best(Belief.single([3.0, 4.0, 1.0], cov))
    assert (pose == [3.0, 4.0, 1.0]).all() and (reported == cov).all()


def test_doubt_between_two_places_is_reported_not_hidden():
    """The heading difference is taken across pi: 0.2 rad, not 2 pi - 0.2."""
    means = np.array([[0.0, 0.0, np.pi - 0.1], [30.0, 0.0, -np.pi + 0.1]])
    covs = np.stack([np.eye(3) * 0.01] * 2)
    pose, cov = _best(Belief(means, covs, np.array([0.6, 0.4])))
    np.testing.assert_allclose(pose, means[0])
    # Expected squared offset from the reported pose: 0.4 * 30^2, and 0.4 * 0.2^2 for the heading.
    np.testing.assert_allclose(np.diag(cov), [360.01, 0.01, 0.026], atol=1e-9)
