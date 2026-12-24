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

## Known limits to carry into the report

- NCLT ground truth is a SLAM graph whose factors include the supplied odometry, so errors in the
  strong setup are not independent of the ground truth.
