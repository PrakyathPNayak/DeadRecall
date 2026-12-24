# Novelty note (Phase 0, 2026-12-24)

**Basis:** ten web searches, the arXiv abstracts of thirteen papers, and the method passages (not
the full text) of CROSS and SSP-SLAM. "Not found" below means "not found by this search", not
"does not exist". Revised the same day, after reading those passages.

## Closest work

| Work | What it already does | What it leaves open for us |
|---|---|---|
| CROSS, [2605.02227](https://arxiv.org/abs/2605.02227) (May 2026) | Turns each retrieval into a pose mode, propagates a bounded Gaussian mixture with odometry, commits only persistent modes. Stored keyframe poses are mixtures too and are smoothed by pose-graph optimisation. Tests noisy odometry and aliasing | In the passages read: no position-encoded keys, no cost or staleness of a position-dependent index. Needs RGB-D relative pose, not proprioception alone |
| Pose-constrained loop closure, [1912.12367](https://arxiv.org/abs/1912.12367) (2019) | Uses the odometry pose **and variance** to choose candidate areas, then retrieves by appearance inside them | The simple rival to K3. Now baseline K5 |
| FILD, [1911.10752](https://arxiv.org/abs/1911.10752) | Incremental HNSW for loop closure | Appearance only; no mention of stored positions being corrected |
| Doherty et al., [1909.11213](https://arxiv.org/abs/1909.11213) | Max-mixture data association with a null hypothesis | Semantic landmarks, not a retrieval memory |
| Moment-matching PDA, [2609.05941](https://arxiv.org/abs/2609.05941) (Sep 2026) | Folds probabilistic association into iSAM2 as a virtual measurement | Landmarks; preliminary simulation only |
| Off the Radar, [2306.12556](https://arxiv.org/abs/2306.12556) | Uncertainty-aware place embeddings, query rejection, map maintenance | Uncertainty is in appearance, not in the robot's position |
| Retroactive loop closure, [2607.13516](https://arxiv.org/abs/2607.13516) | Uses the optimised pose graph to recover missed loops | Lidar pose-graph method, not a vector index |
| FM-RAG Fusion, [2612.11304](https://arxiv.org/abs/2612.11304) (Dec 2026) | Keeps a spatial memory consistent through loop closures, for language queries | The memory is not used as a position sensor |
| SSP-SLAM, [10.3389/fnins.2023.1190515](https://doi.org/10.3389/fnins.2023.1190515) | Learns an associative map between Fourier-type location codes and landmark features, recalls a location to correct path integration, and shifts location codes by binding | W4 with D2 is close to this. It names explicit sensor uncertainty as future work. Small artificial worlds |
| Haptic localisation, [2108.08015](https://arxiv.org/abs/2108.08015) | Proprioception-only localisation on a prior map | Needs a prior map; W1 builds its own |
| Position from vibration, [2303.03942](https://arxiv.org/abs/2303.03942) | Learns the road signature of route segments from one IMU | Prior art for W1. Trained on a known route rather than written online |

## What we may and may not say

- **Not new:** multi-hypothesis retrieval with odometry (CROSS), null hypotheses, soft association,
  HNSW for loop closure, Fourier position codes, attenuating a code by its uncertainty, using pose
  uncertainty to restrict the search, correcting stored poses, recognising places by vibration.
- **Narrowed candidate contribution:** (a) position-encoded retrieval keys attenuated by the
  *robot's own* pose uncertainty, compared fairly with
  re-ranking (K4) and uncertainty gating (K5); and (b) keeping such keys valid
  while the map moves, by rotating the query instead of rewriting the vectors (M3). No paper doing
  either turned up.
- **Most defensible output:** the measured map of when each part helps, including negative results.
- Mixture decoding (D3) must be described as following CROSS and Doherty et al.

## Still to do before any novelty claim in the final report

1. Read CROSS and SSP-SLAM end to end, and check CROSS's code if it is released.
2. Check the citations of 1912.12367 for later work that puts pose uncertainty inside the key.
3. Repeat the search for (a) and (b) near the end of the project.
