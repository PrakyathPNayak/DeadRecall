"""Each expected value here is worked out by hand, not copied from the code's output."""

import numpy as np
import pytest

from deadrecall.arena import metrics as m


def poses(*rows):
    return np.array(rows, float)


LINE = np.array([[i, 0.0, 0.0] for i in range(11)])  # 10 m along x, 1 m steps


def test_ate_is_the_rms_of_the_distances():
    truth = poses([0, 0, 0], [1, 0, 0])
    est = poses([0, 0, 0], [4, 4, 0])  # errors 0 and 5
    assert m.ate(est, truth) == pytest.approx(np.sqrt(25 / 2))
    assert m.final_drift(est, truth) == pytest.approx(5.0)


def test_alignment_is_off_by_default_and_removes_a_rigid_motion_when_asked():
    c, s = np.cos(0.7), np.sin(0.7)
    truth = poses([0, 0, 0], [2, 0, 0], [2, 1, 0])
    est = truth.copy()
    est[:, :2] = truth[:, :2] @ np.array([[c, s], [-s, c]]) + [3.0, -4.0]
    assert m.ate(est, truth) > 3
    assert m.ate(est, truth, align="se2") == pytest.approx(0, abs=1e-12)
    # A shape error survives alignment: 3 m against 1 m apart leaves 1 m at each end.
    long, short = poses([0, 0, 0], [3, 0, 0]), poses([0, 0, 0], [1, 0, 0])
    assert m.ate(long, short, "se2") == pytest.approx(1)
    with pytest.raises(ValueError):
        m.ate(est, truth, align="scale")


def test_non_finite_estimates_are_infinitely_bad():
    est = LINE.copy()
    est[3, 0] = np.nan
    assert m.ate(est, LINE) == m.final_drift(est, LINE) == m.relative_error(est, LINE, 5) == np.inf


def test_relative_error_of_a_scale_error():
    est = LINE.copy()
    est[:, 0] *= 1.1  # every 5 m segment comes out 0.5 m too long
    assert m.relative_error(est, LINE, 5.0) == pytest.approx(0.1)
    assert m.relative_error(est, LINE, 11.0) is None


def test_relative_error_ignores_a_shared_offset_but_not_heading():
    shifted = LINE + [5.0, -2.0, 0.0]
    assert m.relative_error(shifted, LINE, 4.0) == pytest.approx(0, abs=1e-12)
    # Same positions, but the robot believes it faces +y: the motion differs by a 90 degree turn.
    turned = LINE + [0.0, 0.0, np.pi / 2]
    assert m.relative_error(turned, LINE, 4.0) == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize(
    "error, baseline, failed",
    [
        (1, 2, False),
        (2, 2, False),
        (2.1, 2, True),
        (np.inf, 2, True),
        (np.inf, np.inf, True),
        (5, np.inf, False),
        (np.nan, 2, True),
    ],
)
def test_failure_rule(error, baseline, failed):
    assert m.is_failure(error, baseline) is failed


def test_nees_by_hand_with_heading_wrap():
    truth = poses([0, 0, np.pi - 0.1])
    est = poses([1, 2, -np.pi + 0.1])  # heading error 0.2 across the wrap
    cov = np.diag([1.0, 4.0, 0.01])[None]
    assert m.nees(est, cov, truth)[0] == pytest.approx(1 + 1 + 4)
    assert m.nees(est, cov, truth, dim=2)[0] == pytest.approx(2)


def test_nees_of_a_singular_covariance_is_infinite():
    assert m.nees(poses([1, 0, 0]), np.zeros((1, 3, 3)), poses([0, 0, 0]))[0] == np.inf


def test_nees_bounds_match_the_textbook():
    # chi-square quantiles with 100 degrees of freedom: 74.22 and 129.56.
    assert m.nees_bounds(50, 2) == pytest.approx((74.22 / 50, 129.56 / 50), abs=1e-3)


def test_nees_consistency_separates_honest_from_overconfident():
    rng = np.random.default_rng(0)
    honest = list(rng.chisquare(3, (20, 2000)))
    ok = m.nees_consistency(honest, 3)
    assert ok["inside"] == pytest.approx(0.95, abs=0.02)
    assert ok["mean"] == pytest.approx(1, abs=0.05)
    assert m.nees_consistency([4 * v for v in honest], 3)["above"] > 0.99
    assert m.nees_consistency([], 3)["n_runs"] == 0


def test_coverage():
    assert m.coverage(np.array([0.0, 5.9, 6.1, np.inf]), dim=2) == 0.5  # threshold 5.99


def recall(retrieved, **changes):
    # Entries 10, 11, 12 really written at x = 0, 100, 0; the last one is a novel look.
    args = dict(
        query_xy=np.array([[1.0, 0.0]]),
        query_t=np.array([100.0]),
        query_novel=np.array([False]),
        retrieved=[np.array(retrieved, int)],
        entry_ids=np.array([12, 10, 11]),
        entry_xy=np.array([[0.0, 0], [0, 0], [100, 0]]),
        entry_t=np.array([5.0, 5, 5]),
        entry_novel=np.array([True, False, False]),
        exclude_recent=20.0,
    )
    return m.recall_counts(**{**args, **changes})


def test_recall_counts_hits_by_rank():
    assert recall([10, 11]) == {"answerable": 1, "hit@1": 1, "hit@10": 1}
    assert recall([11, 10]) == {"answerable": 1, "hit@1": 0, "hit@10": 1}
    assert recall([]) == {"answerable": 1, "hit@1": 0, "hit@10": 0}


def test_recall_skips_queries_that_nothing_could_answer():
    none = {"answerable": 0, "hit@1": 0, "hit@10": 0}
    assert recall([10], query_novel=np.array([True])) == none
    assert recall([11], query_t=np.array([20.0])) == none  # all entries are too recent
    assert recall([11], query_xy=np.array([[50.0, 0.0]])) == none


def test_recall_rejects_an_id_that_was_never_written():
    with pytest.raises(KeyError):
        recall([99])


def test_false_associations():
    q = np.array([[0.0, 0], [0, 0], [0, 0]])
    chosen = [np.array([2.0, 0]), np.array([30.0, 0]), None]
    assert m.false_association_counts(q, chosen) == {"associations": 2, "false": 1}
    assert m.rate(1, 2) == 0.5 and m.rate(0, 0) is None
