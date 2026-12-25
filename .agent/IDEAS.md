# Ideas and verdicts

Status: `todo`, `built`, `screened`, `finalist`, `dropped`. A verdict needs a run id.
New ideas: add a row, plus a paragraph below with the hypothesis and the result that would kill it,
**before** writing code.

| Id | Idea | Phase | Status | Verdict |
|---|---|---|---|---|
| K0 | Appearance only | 1 | built |  |
| K1 | Classic sinusoidal, map-normalised | 2 | built | Fails under drift and map growth, as expected (pilot_b) |
| K2 | Fixed metric scale | 2 | built | Fails under drift (pilot_b) |
| K3 | K2 with uncertainty attenuation | 2 | built | Beats K4 when look-alikes fill its shortlist (`fig8` x40, up to 20 m), not when the shortlist is 300. Beats K5 on recall@1 on `fig8` (review P1) |
| K4 | K0 search, then position re-rank | 2 | built | Shortlist size decides it: 50 loses to K3 at x40, 300 does not (review P1) |
| K5 | Uncertainty gate on position, then K0 search inside it | 2 | built | Cannot order look-alikes inside its gate; fails with an overconfident covariance (pilot_b, review P1) |
| D0 | Top-1 | 1 | built | |
| D1 | Weighted mean | 1 | built | |
| D2 | Phase decoding | 2 | todo | |
| D3 | Gaussian mixture + null | 1 | built | |
| F0 | Gated EKF | 1 | built | |
| F1 | Probabilistic-association EKF | 1 | built | |
| F2 | Several hypotheses: Gaussian sum (`F2`), particles if that is not enough | 1 | built | Fewer failures than F1 on 40 studied seeds: 3 against 9 at x10, 4 against 14 at x40 (`runs/f2_dev`, commit 6769097). Passed gate 3 (`dee438d`). Merge fault on surveyed maps still to fix |
| F3 | Sliding-window factor graph with EM | 3 | todo | |
| F4 | Factor graph with max-mixture | 3 | todo | |
| M0 | Never corrected | 1 | built |  |
| M1 | Delete and re-insert | 2 | todo | |
| M2 | Periodic rebuild | 2 | todo | |
| M3 | Submap-local, query moved | 2 | todo | |
| W1 | Proprioceptive keys | 2 | todo | |
| W2 | Path-shape keys | 2 | todo | |
| W3 | Sequence retrieval | 2 | todo | |
| W4 | Superposition memory | 2 | todo | |
| W5 | Selective writing | 2 | todo | |
| W6 | Tail rescue | 3 | todo | |

## Added ideas

**F2, several hypotheses instead of one Gaussian (lead, 2026-12-25; brought forward because gate 2
failed).** PROJECT.md lists F2 as a particle filter. We start with a sum of Gaussians, because `Belief` and
`wheel_gyro` already carry several components with their own heading and bias covariance, while
particles would need the unmodelled gyro bias sampled. Each doubtful match opens a branch and "none of
these" keeps the old one; branches are weighed by later observations, merged and pruned. Hypothesis:
F1 fails at x40 because it must accept or refuse each match at once. Delaying that choice should raise
coverage and lower the failure rate there. It is killed if, on fresh seeds, F2 has no fewer failures
than F1 at x10 and x40, or if its coverage at x40 is still under 85%. Expected weak point: successive
observations of one look-alike are not independent, so a wrong branch can collect evidence many times.

**K5, uncertainty-gated appearance search (lead, 2026-12-24).** Keep only entries within a
Mahalanobis gate of the prior, using prior plus entry covariance, then rank those by appearance.
From 1912.12367. Hypothesis: with a calibrated covariance this gives most of K3's benefit with no
position encoding, because a wide gate also hands control back to appearance. It is killed if K3 or
K4 has clearly higher recall@10 at every drift level. It should fail when the covariance is
overconfident, so test it with the covariance deliberately too small as well. If K5 matches K3, the
position-encoded key is not worth its complexity, and the report must say so.
