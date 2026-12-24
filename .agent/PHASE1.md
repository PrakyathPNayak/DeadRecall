# Phase 1 integration sheet

Names, parameters and defaults that let four people build in parallel. `contracts.py` wins over this
file. A plug-in lives in its own module and registers with `deadrecall.registry.register`.

## Gate
Reproduce the **ordering** of Pilot A (PROJECT.md 2.1), or explain the difference:
1. `prior_map`: memory pre-filled with true positions (Pilot A as it was).
2. `online`: memory written by the drifting estimator itself. **This is the gate.**
Conditions: alias x1/novel 0, x4/0.1, x10/0.1, x40/0.3. Figure-eight, 3 laps, a query every 5 steps,
k = 10, tuning seeds 1000-1019. Report median, p95, worst seed and failure rate for every cell.

## Plug-ins
| Axis | Name | Module | Parameters (defaults) |
|---|---|---|---|
| world | `fig8` | `world/fig8.py` | `laps=3, alias=1, novel=0.0, dim=64, obs_every=5, dt=0.1, speed=1.0, drift=1.0, ...` |
| proprio | `wheel_gyro` | `world/proprio.py` | `sigma_v, sigma_omega, sigma_bias` (nominal, read from `SensorLog.nominal`) |
| memory | `standard` | `memory/standard.py` | `key="K0", index="exact", update="M0"`, plus per-part dicts |
| key | `K0` | `memory/keys.py` | |
| index | `exact` | `memory/exact.py` | float32 inner product, tombstones on delete |
| update | `M0` | `memory/updates.py` | |
| appearance | `kde_ratio` | `estimation/appearance.py` | `fit(same, different)`; monotone, finite at the extremes |
| decoder | `D0` `D1` `D3` | `estimation/decoders.py` | `sigma_place=1.5` m added to entry covariance; D3 also `null_prior` |
| fusion | `F0` `F1` | `estimation/ekf.py` | `gate=0.99` (chi-square), `correlation="ci"`, `"inflate"` or `"none"` |

- Decoders get the fitted model as the keyword `appearance_model`. Arena fits it on the calibration
  seeds, using ground truth, and passes in only the fitted object.
- D0 and D1 return `null_weight = 0`. Gating belongs to F0, so "top-1" is D0 with F0 `gate=1.0`, and
  "top-1, gated" is D0 with F0 `gate=0.99`.
- F1 scores components against the prior, with the null at a uniform spatial density
  `1 / area`; `area` is a parameter, never the true map extent.
- Pilot A's drift should land near 10 m median for dead reckoning. `drift` scales all noise.

### Settings for the gate, fixed before any gate run (lead, 2026-12-24)
Extra parameters: D1 `include_spread=True`; D3 `null_prior=0.1`, `merge_radius=3.0`,
`place_prior="occupancy"|"entry"`, `area=1e4`; F1 `area=1e4`; F0 and F1 `inflation=4.0`.
Keep `area` equal in D3 and F1, or the null odds are wrong.

| | `prior_map` | `online` |
|---|---|---|
| Why | The map is surveyed: independent of the filter, and complete | Written by the filter, incomplete |
| `correlation`, every method | `none` | `ci` |
| D1 | `include_spread: false` (as in Pilot A), and `true` as an extra row | same |
| D3 `place_prior` | `entry`, and `occupancy` as an extra row | `occupancy`, and `entry` as an extra row |
| Extra rows | | D3+F1 and D0+F0 (0.99) with `none` |

One more extra row in both modes: D3+F1 with k = 50 at x10 and x40, since the right place is often
missing from the top 10 there. Trajectory error means RMS position error over time, unaligned.
Worlds come from `configs/data/pilot_a.yaml`.

The gate is judged on the main rows. Extra rows are diagnostics and cannot replace them.

Responsibilities have one row per candidate for D0 and D3. A merged place puts its total on its
leader and 0 on the other members, so association metrics must score the leader's position. With D1
the array is empty.

### Second gate, fixed before it ran (lead, 2026-12-25)
The first gate did not pass (`reports/review/phase1_gate.md`, `reports/GATE1_DIAGNOSIS.md`) and stays
on record. One change: F1 leaves the pose alone when null has more than half of the posterior
(`max_null: 0.5`). Configs `phase1b_*.yaml`, seeds `gate2` (1100-1119), run once. Judged on the main
rows of the online half, with differences from dead reckoning paired by seed:
1. x1, x4 and x10: the mixture's 95% interval is entirely below zero.
2. x40: the median paired difference is below zero and its interval is not entirely above zero.
   The share of updates accepted is reported beside it, since a filter that never acts does no harm.
3. Every condition: the mixture fails on no more seeds than gated top-1.
4. Every condition: the mixture's mean pose coverage is at least 85%.
5. Ungated mean and top-1 are worse than dead reckoning at x4, x10 and x40, as in Pilot A.
6. Gated top-1 losing its advantage at x10 and x40 has a tested cause.
7. Surveyed map: the mixture's 95% interval is entirely below zero in all four conditions.
All seven hold: pass. Otherwise the gate fails, and the next step is a filter that holds several
hypotheses (F2) before any other Phase 2 idea.
Rules 2 (median below zero) and 7 were added after review, before any `gate2` seed was used.
Rule 6 is settled on the tuning seeds: `reports/GATE1_DIAGNOSIS.md`, "Gated top-1".
**Known risk, seen beforehand:** on the estimator's toy loop the rule is safe but timid. Lap-2 median
over 40 seeds is 14.5 m, against 8.8 m for the plain rule and 15.1 m for dead reckoning.

### Third gate, rules fixed before any F2 code (lead, 2026-12-25)
The second gate failed on rule 4 (`reports/GATE2.md`). The same worlds and main rows, plus F2, on new
seeds `gate3` (1200-1219), run once. F2 may be developed on `tuning` and `gate2` seeds only, and the
number of configurations tried is reported. Rules 1 to 5 and 7 of the second gate apply to F2 in place of
the mixture row, and:
8. x10 and x40: F2 fails on fewer seeds than F1 (`max_null: 0.5`) on the same seeds.
Intervals of paired differences are **exact** order-statistic intervals (6th to 15th of 20 values), not
bootstraps. Added before any F2 result was reported to the lead: at gate 2 the two disagreed on rule 1.
**There is no fourth gate.** Each try adds a chance of passing by luck, so if this fails, Phase 1 closes
with that as its result: retrieval helps up to the alias level where the rules hold, and not beyond.
All three gates are reported.

## Simulator requirements
- `SensorLog` and `GroundTruth` are saved as two files by `world/io.py`:
  `save_log`, `load_log`, `save_truth`, `load_truth`. The log must not leak truth through names,
  ordering, metadata, or a descriptor that can be inverted to a place id.
- "Alias xN": N places, spread over the map, share a look. Repeat visits get fresh descriptor noise.
- "Novel": that share of observations has a random descriptor that matches nothing.
- Gyro bias random walk and wheel scale error are drawn per seed. `nominal` holds datasheet values.
- Noise is verified: the empirical spread of dead reckoning over many seeds matches the covariance
  that the proprio model predicts.

## Runner (`arena/runner.py`)
`run_one(config, seed, out_dir)` writes `log.npz`, `truth.npz` and `telemetry.jsonl`; the estimator
loop receives the `SensorLog` only. Scoring is a separate step that reads telemetry and truth.
Loop per observation: predict, query (`exclude_after = t - 20 s`), decode, fuse, apply corrections,
write entry. A new submap starts every 10 m of odometry, its frame being the pose estimate there.
Every run records config, seed and git commit. A crashed run is recorded as a failure, not dropped.
CLI: `uv run python -m deadrecall.arena.run configs/experiments/<file>.yaml`.
