# Skeptic's review of the Phase 1 parts

**Scope:** contracts, memory keys, estimator and world, as merged into `phase1`. The runner and the
gate results are not reviewed here. No held-out seed was used.

**Trace:** raw output is in `reports/review/logs/`. Each file starts with its commit and command.
`sh reports/review/scripts/run_all.sh` regenerates all of them (one process, about 25 minutes). Below,
"script `x.py`" means `uv run python reports/review/scripts/x.py`. Seeds: 4000 and up.

**Verdict: nothing found here blocks the gate.** Two results need rewording before they reach the
final report: Pilot B's conclusion about K3 (P1) and the stated NEES range (W1).

## Summary

| Id | Severity | Problem | Status |
|---|---|---|---|
| P1 | Should fix | "K3 has no win over the best simple method" holds only at Pilot B's settings | Open |
| P2 | Should fix | K3 and K4 ignore the uncertainty of stored positions; K5 uses it | Open |
| E3 | Should fix | At alias x10 and k = 10 the mixture stops trusting right matches once the pose sd nears 10 m | Open |
| W1 | Should fix | `wheel_gyro` NEES reaches 4.9; the docs say 3.9 at most | Open |
| E4 | Note | D3 `occupancy` can claim too much, so "only ever favours null" is wrong | Open, strict xfail |
| L1 | Note | Building the odometry model loads the simulator and `load_truth` | Open, strict xfail |
| C5 | Note | `SensorLog.nominal` has no units or required keys in the contract | Open |
| C8 | Note | `accepted` and `null_weight` mean different things in F0 and F1 | Open |
| C9 | Note | The contract allows a single `dt`; real logs are irregular | Open, for Phase 4 |
| E1 | Note | D3 `occupancy`: null too heavy when the robot is surely at a known place | Accepted as a limit |
| E2 | Should fix | D3 `entry`: merged entries lost prior mass | Fixed, confirmed |
| C1-C4, C6, C7 | Should fix or note | Gaps in contracts, registry and telemetry | Fixed or settled |
| G1 | Would have blocked | Committed gate configs did not match the settings in `PHASE1.md` | Resolved before any run |

## Pilot B

### P1. The claim that K3 never wins depends on the settings (should fix)

`reports/PILOTS_BC.md` says K5, and K4 with the expected kernel, beat K3 at every non-zero drift when
the covariance is honest.

**The table itself survives.** A separate NumPy version, with no code from `src/` or the original
script, gives the same ordering on new seeds, and values within 0.06
(script `pilot_b_check.py table`).

**The general conclusion does not.** Two settings decided it:

* **Length scale.** At l = 5 m the attenuated position term is almost gone by 20 m. K3 was not tuned.
* **Shortlist.** In that world the right place misses K4's top 50 in only 0.3% of queries.

Equal tuning: 16 settings per method, with the same weights and length scales for K3 and K4. Settings
were picked on seeds 4200-4202 and scored on 4300-4309. Drifts are 5, 10, 20 and 40 m. Cells are K3
minus the rival; **bold** means the paired 95% interval is above zero, *italic* below zero.

| World | Metric | K4, shortlist 50 | K4, shortlist 300 | K5 |
|---|---|---|---|---|
| Pilot B | recall@1 | +.002 **+.017** -.003 *-.065* | -.002 **+.020** **+.007** *-.065* | **+.006** **+.014** *-.026* *-.060* |
| | recall@10 | **+.007** **+.007** +.005 *-.008* | .000 .000 -.001 -.002 | +.001 +.001 +.001 *-.006* |
| Noisier descriptors (0.1) | recall@1 | **+.348** **+.153** +.001 -.004 | -.006 -.005 -.002 -.006 | **+.045** +.015 -.019 -.008 |
| | recall@10 | **+.470** **+.465** **+.402** **+.140** | .000 +.001 *-.004* -.009 | **+.005** **+.046** **+.040** **+.025** |
| Perfect look-alikes, 300 per group | recall@1 | **+.618** **+.329** **+.081** **+.016** | -.003 -.001 -.002 -.003 | **+.120** **+.083** **+.039** **+.023** |
| | recall@10 | **+.815** **+.812** **+.700** **+.307** | .000 -.001 -.004 *-.012* | **+.006** **+.049** **+.093** **+.169** |
| Project's `fig8`, x10, 3 laps | recall@1 | -.005 -.003 *-.008* +.007 | -.002 -.001 *-.009* +.005 | **+.039** **+.093** **+.129** **+.138** |
| | recall@10 | +.001 +.001 *-.013* *-.009* | .000 -.001 *-.004* -.001 | **+.001** **+.003** *-.013* +.008 |
| Project's `fig8`, x40, 3 laps | recall@1 | **+.128** **+.046** **+.013** +.005 | .000 -.001 -.002 -.001 | **+.102** **+.109** **+.072** **+.046** |
| | recall@10 | **+.225** **+.190** **+.060** -.007 | .000 -.001 -.006 -.003 | -.002 **+.023** +.014 **+.046** |

**Where K3 wins**

* **Against K4 with 50 candidates:** wherever look-alikes fill the shortlist. On `fig8` x40 this is at
  5 to 20 m. It also holds without tuning: +0.20 and +0.12 recall@10 at 5 and 10 m
  (script `pilot_b_check.py road`).
* **Against K5:** on recall@1 at every drift on both `fig8` roads. K5 ignores position inside its gate,
  so it cannot order look-alikes there.
* **Against K4 with 300 candidates:** never by more than 0.02. The one gain, at 10 and 20 m in the
  Pilot B world, comes with a loss of 0.065 at 40 m, and the two keys had picked different length
  scales.

**How realistic?** `fig8` x40 is one of the gate's own worlds, and its median dead-reckoning error is
9.6 m, so 5 to 20 m of drift is ordinary there. Groups of 300 perfect look-alikes are not realistic.

**What this means**

* The file's explanation survives and is the real result: K3 is a noisy copy of K4's closed form, and
  wins only where K4's shortlist misses. A longer shortlist removes the win.
* "H2 is leaning towards rejection" is not supported. Its rejection rule needs *no* drift level where
  K3's recall@10 is higher with separate 95% intervals. On `fig8` x40 with a shortlist of 50 there are
  two: 0.93 against 0.74 at 5 m, and 0.79 against 0.68 at 10 m, untuned.
* **But the direction is the opposite of H2's claim**, that K3 wins when drift is *large*. K3's lead
  shrinks as drift grows, and on `fig8` x40 it is gone by 40 m.
* The verdict turns on K4's shortlist size, which H2 does not fix. **Settle that size, or tune it,
  and say what "large" means, before Phase 2 looks at H2.**

Command: script `pilot_b_check.py tuned0`, and `tuned1` to `tuned4` for the other worlds.

### P2. K3 and K4 ignore the uncertainty of stored positions (should fix, before Phase 2)

K5's gate adds the covariance of each entry. K3 and K4 `expected` use the query's covariance only. In
Pilot B stored positions are almost exact, so this does not show. An online map has drifted entries.
With stored positions off by 10 m per axis and 5 m of query drift, recall@1 is 0.63 for K3 and 0.82 for
K4. Adding the entry covariance to the same formulas gives 0.90 and 0.92. K5 has 0.96.

Command: script `pilot_b_check.py why`.

## Estimator

### E3. At alias x10 the mixture stops trusting right matches near 10 m (should fix)

One query at a time on `fig8`, with a complete true map and an honest prior, at alias x10 and a pose sd
of 10 m. "Acts" means that one place gets more than half of the responsibility.

| Method | Acts on | Right when it acts |
|---|---|---|
| D3 `entry`, k = 10 (main row, surveyed map) | 0.8% | 100% |
| D3 `entry`, k = 50 | 81% | 92% |
| D3 `occupancy`, k = 10 (main row, online map) | 1.7% | 100% |
| D3 `occupancy`, k = 50 | 1.7% | 100% |
| Bayes over every entry, map known to be complete | 86% | 91% |

* **In `entry` mode the top-10 cut causes it at x10.** Entries that were not retrieved go to null.
* **In `occupancy` mode the model causes it.** All unmapped ground, on or off the road, stays with null.
  That caution has a purpose: on a half-built map, the "every entry" rule was wrong and over 90% sure
  in 18% of queries.

The other worlds differ:

* **x1 and x4** are less affected: at 10 m and k = 10, `entry` still acts on 99% and about 65%.
* **x40 at 3 m:** the decoder is the limit. It acts on about 15% of queries at k = 10, while the
  "every entry" rule acts on 64% and is right in 90% of them.
* **x40 at 10 m:** the information itself is scarce. The "every entry" rule acts on only 23% and is
  right in 49% of them. A larger k does not help: D3 acts on none at k = 50.

The error is conservative, and it touches main gate rows. A weak `mixture_null` row at x10 is therefore
not evidence that the descriptors lack place information. At x40 it may be, once the pose is lost. This
may also feed the known tail: at x10, a pose 10 m uncertain is rarely brought back by single
observations. I have not tested that link.

Commands: scripts `posterior_after_fix.py 10`, `posterior_after_fix.py 50` and
`posterior_calibration.py 10`.

### E1 and E4. The null weight in `occupancy` mode (notes)

**E1, accepted.** Null does not shrink when the robot is surely at a known place. The stated bound of
0.03 holds at a ratio of 35. A typical true match at x40 has a ratio of 8, where the bias for one
isolated place can reach 0.11 (script `posterior_grid.py`).

**E4, open.** The docstring says that the error "only ever favours null". Against an exact posterior over
every entry, D3 claims at least 0.1 too much in these shares of queries (complete map):

| World | k = 10 | k = 50 |
|---|---|---|
| x4, pose sd 10 m | 11.7% | 12.1% |
| x10, worst sd | 2.9% | 1.7% |
| x40, pose sd 5 m | 12.5% | 7.5% |

There are two causes. The firm one is the top-k cut: a look-alike that was not retrieved is scored at a
ratio of 1, and the strict xfail shows this. The other is overlap: places 2 m apart share ground at
`sigma_place` = 1.5 m. The x4 figure comes entirely from that, and depends on my choice to share the
ground out so that it counts once. With the raw overlapping places as the reference, x4 shows no
overclaim. I did not separate the two causes at x40.

In practice this is mild. On a complete map, claims above 0.5 were still right more often than stated in
every condition. The docstring needs correcting, not the gate.

Commands: script `posterior_after_fix.py`; `uv run pytest tests/adversarial/test_adv_posterior.py -rx`.

### E2. Lost prior mass in `entry` mode (fixed, confirmed)

Ten merged entries on one place kept 0.47 of the posterior instead of 0.90. With the fix in `9d0941d`
they keep 0.90 however they merge. `entry` now exceeds the exact value by 0.1 only at x40 (up to 7% of
queries) and in 2.5% or less elsewhere.

Command: script `posterior_grid.py`, part 3.

## World

### W1. The NEES of `wheel_gyro` goes beyond the documented range (should fix the text)

`proprio.py` and `DECISIONS.md` give a mean NEES of 2.1 to 3.9 (ideal 3). That came from four start
points. Over 40 start points and 400 new seeds it runs from 2.0 to 4.9. For stretches of 150 to 300 m,
20% to 32% of the start points exceed 3.9. At the worst one, 19.5% of runs fall outside the 95% bound.

This is overconfident, but it applies to stretches that start mid-run from a known pose. With
independent fixes every 20 to 250 m the filter is close to consistent: mean NEES 2.9 to 3.1, with 4% to
6% of cases outside the 95% bound.

Command: script `world_scan.py`.

## Leaks

### L1. Building the odometry model loads the simulator (note)

`wheel_gyro` lives in `deadrecall.world`. Building it by name imports that whole package, including
`fig8` and `load_truth`. Nothing uses them, so this is exposure and not a leak. It does mean that a
process which forbids those imports cannot use the registry for this model.

The original static test also misses `contracts.GroundTruth` used as an attribute,
`from deadrecall import world`, `build("world", ...)`, and `world/proprio.py` itself. The scan in
`tests/adversarial/test_adv_leaks.py` covers all four and finds nothing.

Command: `uv run pytest tests/adversarial/test_adv_leaks.py -rx`.

## Contracts

| Id | Finding | Evidence | Status |
|---|---|---|---|
| C1 | `Belief` accepted NaN weights, and F0 then fused them as a sure match | Test | Fixed |
| C2 | Negative or asymmetric covariances were accepted, and their frame was not stated | Test | Fixed |
| C3 | Two modules could register one plug-in name; the later import won silently | Test | Fixed |
| C4 | With Unix time stamps, `wheel_gyro` reports a heading sd of 34 rad | One lap, stamps offset by 1.3e9 s | Settled: time starts at 0 |
| C5 | The sigmas in `nominal` are densities (per root second), but only `proprio.py` says so | Reading | Open |
| C6 | Telemetry wrote NaN, which is not JSON | Test | Fixed |
| C7 | `wrap_angle` could return +pi | Test | Fixed |
| C8 | F1 reports `accepted` even when null has almost all the weight. F0 reports `null_weight` 0 when covariance intersection changed nothing | Direct calls | Open |
| C9 | `predict` takes one `dt`, so irregular samples are integrated wrongly without an error | Reading | Open |

* **C2 leaves a trap for Phase 3.** GTSAM expects covariances in the pose's own frame. Handing it
  `odom_cov` as it stands swaps the x and y uncertainty after a 90 degree turn: 1.31 and 0.30 m become
  0.30 and 1.31 m. Rotate first (script `covariance_frames.py`).
* **C8 matters for metrics.** Acceptance rates of F0 and F1 cannot be compared.
* **C4 is not enforced.** The contract states the rule, but a loader that breaks it gets no error.

Commands: `uv run pytest tests/adversarial/test_adv_contracts.py` for the tests, script
`contract_calls.py` for C4 and C8.

### G1. Gate configs did not match the settings sheet (resolved)

At `b3a8d2c` the main rows lacked `place_prior: entry` and `include_spread: false`, and the extra rows
were missing. The configs now on `phase1` match the sheet. A re-run of the gate table must still check
each run's own `experiment.yaml`.

Command: `git diff b3a8d2c phase1 -- configs/experiments/phase1_online.yaml`, and the same for
`phase1_prior_map.yaml`.

## Claims that survived

| Claim | How I tried to break it |
|---|---|
| No estimator plug-in needs ground truth | Every key, decoder and fusion rule gives bit-identical output in a process where opening truth, creating it or importing the simulator raises |
| The estimator does not look ahead | Replacing the rest of the log leaves all earlier estimates bit-identical |
| Descriptors do not reveal novelty by themselves | Norm, extremes, kurtosis, sum and low-order bits: no difference |
| The fitted ratio keeps no training samples | Inspected its state; the order of the samples does not matter |
| Covariance intersection is optimal and safe | 2,000 random cases against a numerical minimum; the strongest possible correlations never exceeded the claimed covariance |
| Memory is ignored until `trace(P_xy R^-1) > 3` | No exception in the same cases |
| F1's weights, mean and covariance are right | Sampling and grid integration agree to 0.005 sd |
| Appearance is not counted twice between D3 and F1 | Odds between places match the exact posterior at every uncertainty tried |
| Taking the best of several looks does not inflate evidence | Mean ratio on wrong places is 0.98 to 1.02 for up to 12 looks |
| D3 with `occupancy` rarely trusts look-alikes on an unmapped road | At most 0.4% of queries at k = 10, and never above 90% sure |
| The simulator injects the noise it states | 400 new seeds against a separate five-state reference: mean NEES 2.76 to 3.13 |
| Dead reckoning drifts about 10 m | Median RMS 9.6 m, worst of 400 seeds 23.9 m |
| K5 fails with an overconfident covariance | Recall@1 of 0.54 at 5 m and 0.24 at 40 m, when a quarter of the true sd is reported |

## Not checked

* The runner's scoring and the gate results.
* Tuned keys with an overconfident or an elongated prior. All of P1 uses an honest, round one.
* D3 and F1 inside the closed loop. E1 to E4 use single queries with true map positions.
* Pilot C, HNSW and real data.
