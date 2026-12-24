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
