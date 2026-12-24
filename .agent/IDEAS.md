# Ideas and verdicts

Status: `todo`, `built`, `screened`, `finalist`, `dropped`. A verdict needs a run id.
New ideas: add a row, plus a paragraph below with the hypothesis and the result that would kill it,
**before** writing code.

| Id | Idea | Phase | Status | Verdict |
|---|---|---|---|---|
| K0 | Appearance only | 1 | todo | |
| K1 | Classic sinusoidal, map-normalised | 2 | todo | |
| K2 | Fixed metric scale | 2 | todo | |
| K3 | K2 with uncertainty attenuation | 2 | todo | |
| K4 | K0 search, then position re-rank | 2 | todo | |
| K5 | Uncertainty gate on position, then K0 search inside it | 2 | todo | |
| D0 | Top-1 | 1 | todo | |
| D1 | Weighted mean | 1 | todo | |
| D2 | Phase decoding | 2 | todo | |
| D3 | Gaussian mixture + null | 1 | todo | |
| F0 | Gated EKF | 1 | todo | |
| F1 | Probabilistic-association EKF | 1 | todo | |
| F2 | Particle filter | 2 | todo | |
| F3 | Sliding-window factor graph with EM | 3 | todo | |
| F4 | Factor graph with max-mixture | 3 | todo | |
| M0 | Never corrected | 1 | todo | |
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
