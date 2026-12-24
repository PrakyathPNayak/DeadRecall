# Ideas and verdicts

Status: `todo`, `built`, `screened`, `finalist`, `dropped`. A verdict needs a run id.
New ideas: add a row, plus a paragraph below with the hypothesis and the result that would kill it,
**before** writing code.

| Id | Idea | Phase | Status | Verdict |
|---|---|---|---|---|
| K0 | Appearance only | 1 | built |  |
| K1 | Classic sinusoidal, map-normalised | 2 | built | Fails under drift and map growth, as expected (pilot_b) |
| K2 | Fixed metric scale | 2 | built | Fails under drift (pilot_b) |
| K3 | K2 with uncertainty attenuation | 2 | built | Behind K4 and K5 at every drift, untuned (pilot_b) |
| K4 | K0 search, then position re-rank | 2 | built | Expected-kernel form is the most robust so far (pilot_b) |
| K5 | Uncertainty gate on position, then K0 search inside it | 2 | built | Best with an honest covariance, worst with an overconfident one (pilot_b) |
| D0 | Top-1 | 1 | built | |
| D1 | Weighted mean | 1 | built | |
| D2 | Phase decoding | 2 | todo | |
| D3 | Gaussian mixture + null | 1 | built | |
| F0 | Gated EKF | 1 | built | |
| F1 | Probabilistic-association EKF | 1 | built | |
| F2 | Particle filter | 2 | todo | |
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

**K5, uncertainty-gated appearance search (lead, 2026-12-24).** Keep only entries within a
Mahalanobis gate of the prior, using prior plus entry covariance, then rank those by appearance.
From 1912.12367. Hypothesis: with a calibrated covariance this gives most of K3's benefit with no
position encoding, because a wide gate also hands control back to appearance. It is killed if K3 or
K4 has clearly higher recall@10 at every drift level. It should fail when the covariance is
overconfident, so test it with the covariance deliberately too small as well. If K5 matches K3, the
position-encoded key is not worth its complexity, and the report must say so.
