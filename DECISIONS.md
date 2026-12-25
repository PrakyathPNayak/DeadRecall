# Decisions

Format: choice, reason, alternatives. Newest last.

| # | Date | Choice | Reason | Alternatives |
|---|---|---|---|---|
| 1 | 2026-12-24 | 2D position plus heading | Section 13 default | 3D after Phase 3 |
| 2 | 2026-12-24 | Python 3.12, NumPy 2.5, `gtsam` 4.3.0 stable, `hnswlib` 0.8.0 | All installed and smoke-tested here. `hnswlib` has no wheel and builds from source | `usearch` 2.26.6 (wheel resolves); `gtsam-develop` |
| 3 | 2026-12-24 | `Fusion.update` takes a third argument, `StepContext` | Section 8's two-argument form gives F3/F4 no anchor ids or odometry factors, so they could not keep anchors as variables | Hidden state shared between memory and fusion |
| 4 | 2026-12-24 | `Memory.query` returns raw cosine similarity as well as the key's own score | The appearance likelihood must be calibrated on cosine whatever key did the search | One score per key, calibrated per key |
| 5 | 2026-12-24 | Data budget 20 GB, and lidar archives streamed | 44 GB free on a disk that is 90% full. Three archives are about 45 GB | Free up space; 60 GB as in the spec |
| 6 | 2026-12-24 | NCLT sessions as in `configs/splits.yaml` | Chosen on season and archive size only | Random draw |
| 7 | 2026-12-24 | NCLT weak setup = raw wheel speeds + MEMS IMU | The NCLT paper (section 4) says supplied odometry is an EKF over wheel encoders and the fibre-optic gyro | Supplied odometry, run as the strong setup |
| 8 | 2026-12-24 | At most 4 subagents at once, tests run on 4 workers | 12 threads and 17 GB RAM, about 7 GB of it free | 5 at once, as the spec allows |
| 9 | 2026-12-24 | Makefile uses no variables or `.PHONY` | The user's shell aliases `make` to `just`; the file must work under both | GNU-only Makefile |
| 10 | 2026-12-24 | Add K5 (uncertainty gate, then appearance) to the key axis | 1912.12367 already does this; without it K3 could win against too weak a field. H2 is unchanged and K3 against K5 is reported beside it | Leave the key axis as specified |
| 11 | 2026-12-24 | The lead finished the Phase 1 memory part | The memory agent was stopped with a sound draft; only tests were missing | Restart the agent |
| 12 | 2026-12-24 | K4 has two forms, distance and expected kernel | The second uses the same uncertainty as K3, so K3 is compared with an equally informed baseline | Distance only, as in the pilot |
| 13 | 2026-12-24 | Fourier noise floor taken as `1/sqrt(2m)` | Derived and measured: standard deviation is `(1 - k^2)/sqrt(2m)`. The spec's `1/sqrt(m)` is 1.4 times too high | |
| 14 | 2026-12-24 | Integration happens on branch `phase1` | The lead works in a separate worktree; `main` moves when the gate is settled | Commit to `main` directly |
| 15 | 2026-12-24 | Appearance evidence is applied in the decoder only | Otherwise D3's weights and F1's responsibilities count it twice | Apply it in fusion |
| 16 | 2026-12-24 | Gate settings: `none` and `entry` on a surveyed map, `ci` and `occupancy` online | Follows from who wrote the map and whether it is complete. Fixed before any gate run; the alternatives run as extra rows | One setting for both |
| 17 | 2026-12-24 | Contract gaps for F3/F4 are left open until Phase 3 | F3 needs entry covariance relative to its submap, submap covariances, and a ratio per candidate. Phase 1 does not | Widen the contract now |
| 18 | 2026-12-24 | Trajectory error is the RMS over time, unaligned | Standard definition; the start pose is known. The pilot did not say which it used | Mean or median over time |
| 19 | 2026-12-24 | Gate keeps k = 10, with k = 50 as an extra row at x10 and x40 | Matches Pilot A. In a scratch check the top 10 held the right place 61% of the time at x10 and 21% at x40 | Raise k for every row |
| 20 | 2026-12-25 | D3 `entry`: retrieved entries keep their whole prior mass, shared equally by the distinct places | Bug found by the skeptic (E2): four merged entries kept a quarter of their mass, which favoured null. Fixed with 586 surveyed-map gate runs finished but **unscored and unseen**; that attempt (`3563fbd`) is void and the half is rerun | Mass in proportion to the entry count, which counts repeat visits twice |
| 21 | 2026-12-25 | D3 `occupancy` keeps its fixed null share | E1: for one isolated place, a bias towards null of up to 0.03 at a ratio of 35 and about 0.11 at 8 (typical at x40). Corrected 2026-12-25 by the skeptic: it is not always towards null, because look-alikes cut from the top k make the retrieved one over-believed (E4). An exact version needs fusion to undo the decoder's odds | Move the null odds into F1 |
| 22 | 2026-12-25 | Contracts tightened: time starts at 0, `Belief` checks weights and covariances, telemetry refuses NaN, plug-in names cannot clash across modules | Gaps C1-C4, C6 and C7 found by the skeptic | |
| 23 | 2026-12-25 | For H2, "large drift" means a pose standard deviation of 20 m or more. K4's shortlist is a tuned parameter from {50, 100, 300}, and its cost is reported with its recall | Set before any Phase 2 run. Median dead-reckoning error in `fig8` is about 10 m, so 20 m is twice typical. A fixed shortlist of 50 would decide H2 by itself. The skeptic's Pilot B figures at 20 and 40 m were already known when this was set | Shortlist fixed at 50; large drift at 10 m |
| 24 | 2026-12-25 | The first Phase 1 gate is **not passed** | Online, the ordering holds at x4, is unclear at x10 and is reversed at x40 | Pass it as "explained" |
| 25 | 2026-12-25 | F1 acts only if a match is more likely than not (`max_null=0.5`) | Wrong matches enter through updates that the filter itself mostly disbelieves. One half is a principle and was not tuned | Every 4th observation only, or no covariance intersection; both still fail often at x40 |
| 26 | 2026-12-25 | Second gate on unseen seeds 1100-1119, with written pass rules | Seeds 1000-1019 have been studied closely | Reuse them; use held-out seeds |
| 27 | 2026-12-25 | Coverage is reported as mean and worst seed | A median over seeds hid a seed covered 9% of the time | Median |
| 28 | 2026-12-25 | The second Phase 1 gate **failed** on rule 4, coverage at x40 (80%, needed 85%). F2 comes next | The rules were written before the run and are not relaxed after it (`reports/GATE2.md`) | Pass it because six of seven rules hold |
| 29 | 2026-12-25 | F2 starts as a Gaussian sum, not particles | `Belief` and `wheel_gyro` already carry several components; particles need the gyro bias sampled | Particle filter, as PROJECT.md lists; still open if the sum is not enough |
| 30 | 2026-12-25 | With several hypotheses, the reported pose is the heaviest one and its covariance is the whole belief's second moment about it | Otherwise coverage judges one branch and ignores the doubt. Single-Gaussian results do not change | Covariance of the heaviest branch; mixture mean, a place where the robot may never have been |
| 31 | 2026-12-25 | A third gate on seeds 1200-1219 is the last one | Repeating gates until one passes is not a test | No limit |
| 32 | 2026-12-25 | Paired differences get an exact order-statistic interval | At gate 2, rule 1 at x10 held with the bootstrap and not with the exact interval | Keep the bootstrap |
| 33 | 2026-12-25 | F2's gate row is the first configuration tried: `look_length` 3 m, 30 branches | Nothing was tuned after it. 6 m did about as well, 1.5 m worse, counting every look much worse (20/40 failures at x40) | Pick the best of five |
| 34 | 2026-12-25 | F2 goes to the third gate unchanged, although it is less exact on a surveyed map | Check on seeds 1000-1019, commit 56bbf95 (`runs/check_f2_prior_map`): 1.1 m against F1's 0.3 at x10, with 90% coverage (worst seed 76%); 1.0 against 0.6 at x40; no failures. Likely cause, untested: a match child is lighter than the null child, so a merge keeps the uncorrected pose | Change F2 after seeing this, and use up the last clean test on a new variant |
| 35 | 2026-12-25 | Third Phase 1 gate **passed**, after two that did not. The skeptic's re-score agrees on every rule | `reports/GATE3.md`, `reports/review/phase1_gate3.md` | Report only the gate that passed |
| 36 | 2026-12-25 | First work of Phase 2: fix F2's merge, then test F2 with a wrong noise model | The merge keeps the uncorrected pose in 97% of merges on a surveyed map (confirmed by the skeptic). The filter has only ever been given the true noise | Start screening on a filter with a known fault |

## Known limits to carry into the report

- NCLT ground truth is a SLAM graph whose factors include the supplied odometry, so errors in the
  strong setup are not independent of the ground truth.
- On toys, `inflate` does not keep the filter consistent, it only delays overconfidence. `ci` stays
  consistent but is conservative and less accurate.
- `wheel_gyro` is a 3D approximation: mean NEES 2.0 to 4.9 over all start points (ideal 3), at its worst
  over 100 to 300 m. With independent position fixes it stays close to consistent. Bias and wheel scale are not in the state.
- `fig8` places are discrete, so look-alikes are perfectly ambiguous. Real descriptors are not.
- Tuning seed 1014 is a rare, valid draw (36 m of dead-reckoning error) and will set many worst cases.
