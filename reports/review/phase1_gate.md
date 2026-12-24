# Skeptic's re-score of the Phase 1 gate

**Scope:** `phase1_prior_map` (600 runs) and `phase1_online` (760 runs), both `20261225T015819_9d0941d`,
tuning seeds 1000-1019. Scores come from the raw files only, with code that imports nothing from
`deadrecall.arena`. No held-out seed was used. This was written before reading the lead's trace of x40.

**Reproduce:** `sh reports/review/scripts/run_gate.sh <arena runs folder> <scratch folder>` (three
processes, about 12 minutes). Raw output is in `reports/review/logs/gate_*.txt`; line 1 is the commit.
Below, "script `x.py`" means `uv run python reports/review/scripts/x.py`.

## Verdict

1. **The published tables are correct wherever I checked them.** Section 2 lists the columns.
2. **Pilot A's ordering is not reproduced online as a whole.** It holds at x4, is only partly shown at
   x10, and is reversed at x40. At x1 the ungated methods change places.
3. **The x40 collapse is not a coding slip. It is a defect in how F1 is designed.** Wrong matches cause it, and F1
   lets them in by moving the state even when null holds the majority. Skipping those updates removes most of the
   collapse without using truth. Some of the association problem remains: 20 to 25% of seeds still fail at x40.
4. **I would not pass the gate yet.** "Ordering reproduced" is false, and "the difference explained" is only partly met:
   - x4: reproduced.
   - x1, ungated methods: explained.
   - x10 and x40, mixture: explained, as far as the ablations in section 4 go.
   - x10 and x40, gated top-1 losing its advantage over dead reckoning: **not explained**.

   To pass, I would ask for a corrected F1 in `src/`, a rerun of the online half, and a cause for the gated result.

| Id | Severity | Problem |
|---|---|---|
| G2 | Blocks a claim of "ordering reproduced" | Online, the ordering fails at x40 and is not shown at x10 |
| G3 | Should fix before F1 is used further | F1 moves the state on updates it mostly disbelieves |
| G4 | Should fix | Coverage is published as a median over seeds, which hides bad seeds |
| G5 | Note | p95 is the 19th of 20 values; the tables should say so |
| G6 | Note | On the surveyed map the mean beats top-1 by 1 to 2 m; Pilot A had the reverse |

## 1. Are the runs what they claim to be?

This survived every check (scripts `gate_rescore.py`, `gate_configs.py`):

- All 1360 runs are present and `ok`, on the first attempt, at commit `9d0941d` with a clean tree, 3775 steps each.
- Each run's own config matches "Settings for the gate" in `PHASE1.md`: 0 of 1360 differ.
- Paired methods saw the same world: one log per condition and seed, one odometry per seed, one map per
  condition and seed, one calibration per condition.
- 16 worlds per half, generated again from the registry (seeds 1000, 1007, 1014, 1019), are identical to the saved files.

## 2. Do the numbers agree?

`gate_compare.py` checks 30 and 38 condition x method cells: median, p95, worst value and seed, failures,
final drift, paired difference, pose and position coverage, trusted matches, false associations and
accepted updates. **No mismatch beyond rounding**, once two definitions are matched (G4, G5).

Online main rows. RMS position error in m; my p95 interpolates; failure means worse than dead reckoning on
the same seed; the difference is the paired median, with a bootstrap 95% interval.

| Condition | Method | Median | p95 | Worst (seed) | Fail | Minus dead reckoning | False associations | Pose coverage, mean |
|---|---|---|---|---|---|---|---|---|
| all | dead reckoning | 10.38 | 18.6 | 36.2 (1014) | | | | 92% |
| x1 | mean | 72.58 | 79.5 | 82.4 (1018) | 100% | +62.5 [+58.1, +65.6] | | |
| x1 | top-1 | 65.70 | 68.7 | 69.5 (1008) | 100% | +55.8 [+53.8, +57.8] | | |
| x1 | top-1, gated | 6.25 | 11.7 | 22.3 (1014) | 20% | -3.8 [-7.8, -1.6] | 32 of 14750 | 90% |
| x1 | mixture + null | 4.10 | 8.0 | 22.6 (1014) | 5% | -5.8 [-8.9, -3.1] | 0 of 23739 | 97% |
| x4 | mean | 85.46 | 92.0 | 95.3 (1002) | 100% | +74.9 [+73.0, +78.5] | | |
| x4 | top-1 | 78.67 | 83.7 | 83.9 (1000) | 100% | +68.6 [+66.5, +71.7] | | |
| x4 | top-1, gated | 6.71 | 10.8 | 22.0 (1014) | 20% | -3.4 [-6.7, -1.2] | 112 of 3676 (3.0%) | 93% |
| x4 | mixture + null | 4.41 | 24.9 | 64.4 (1019) | 15% | -4.7 [-8.4, -2.4] | 81 of 13142 (0.6%) | 95% |
| x10 | mean | 88.72 | 104.0 | 105.1 (1008) | 100% | +76.4 [+74.8, +81.3] | | |
| x10 | top-1 | 78.92 | 87.5 | 87.7 (1002) | 100% | +69.0 [+66.6, +72.6] | | |
| x10 | top-1, gated | 14.58 | 30.6 | 31.9 (1005) | 55% | +1.0 [-2.0, +3.6] | 218 of 1316 (16.6%) | 68% |
| x10 | mixture + null | 6.51 | 55.1 | 87.2 (1008) | 45% | -1.2 [-3.3, +2.1] | 472 of 11749 (4.0%) | 88% |
| x40 | mean | 88.73 | 99.8 | 100.6 (1011) | 100% | +77.5 [+74.0, +79.3] | | |
| x40 | top-1 | 78.32 | 83.8 | 85.0 (1003) | 100% | +68.8 [+67.8, +71.1] | | |
| x40 | top-1, gated | 13.11 | 26.9 | 36.4 (1001) | 70% | +1.4 [-1.6, +6.6] | 512 of 723 (70.8%) | 62% |
| x40 | mixture + null | 93.23 | 124.2 | 129.8 (1015) | 95% | +84.0 [+65.4, +97.6] | 364 of 910 (40.0%) | 81% |

The surveyed-map rows and all extra rows are in `logs/gate_prior_map.txt` and `logs/gate_online.txt`.

**G4 (should fix).** The published coverage is the median over seeds. Dead reckoning shows 100% where the mean
is 92%: seed 1014 is covered 9% of the time, and seeds 1000, 1019 and 1009 76 to 82%. Publish the mean and the worst seed.
The published "accepted" column is a median over seeds too.

**G5 (note).** Published p95 is the 19th of 20 sorted values. Interpolating gives 18.6 instead of 17.7 for dead
reckoning, and 24.9 instead of 22.8 for the mixture at x4. Either is fine if named.

## 3. Is Pilot A's ordering reproduced?

Judged on paired differences, not on the order of medians: a step holds if its 95% interval excludes zero
(script `gate_order.py`). No correction was made for the number of comparisons.

**Surveyed map: yes, with one exception (G6).** Mixture beats gated, gated beats dead reckoning, and dead
reckoning beats both ungated methods at x4, x10 and x40, on at least 19 of 20 seeds each. At x1 all four memory
methods tie at about 0.2 m. The exception is mean against top-1: Pilot A had top-1 well ahead (30.0 against
59.6 m at x4), and here the mean is ahead by 1.1, 2.2 and 2.0 m. I have no explanation, and it does not touch the main claim.

**Online (G2):**

| Condition | Verdict | Why |
|---|---|---|
| x1 | Differs, explained | Mixture and gated beat dead reckoning. Ungated mean and top-1 are 56 to 62 m worse, where the pilot had them tied for best. They must accept a match on lap 1, when almost nothing in memory can be right: they are already 78 and 67 m off on lap 1. Mixture against gated is unclear (-0.4 [-3.2, +0.0]) |
| x4 | **Reproduced** | Every step holds. The tail is long: 15% failures, worst 64 m |
| x10 | **Partly shown** | Both beat the ungated methods. Mixture against dead reckoning, mixture against gated, and gated against dead reckoning are all unclear (the last held in Pilot A). The mixture has the best median (6.5 m) and fails on 45% of seeds |
| x40 | **Reversed** | The mixture is 84 m worse than dead reckoning and 78 m worse than gated, on 19 of 20 seeds each. Gated against dead reckoning is unclear |

No memory method is shown to help online beyond x4.

## 4. Is the x40 collapse a bug?

### Not a coding slip
I wrote the chain again from its documentation: odometry, retrieval, merging, null odds, gate,
intersection, moment matching and writing (script `gate_replay.py`).

- **Step by step it matches.** Started from the logged state at every step, over all 80 online mixture runs, it
  differs by at most 5e-7 m, 1e-8 rad and 2e-8 of the covariance (`logs/gate_steps.txt`).
- **Run freely it matches too, except where rounding grows.** At x40 the largest gap is 0.26 m (seed 1008). At x10
  three seeds that were already lost (1003, 1006, 1008) separate by 28 to 130 m. Adding 1e-9 m to the first pose
  separates the same three, so their exact errors may not repeat on another machine. That includes
  the published x10 worst seed: 1008 gives 87.2 m in the run, 93.3 in the replay and 88.9 with the nudge. The failure rate is 45% in all three.

**Limits.** The replay shares the fitted appearance ratio with `src/`. I took one detail from `src/`, wrapping
component headings; without it, all six seeds I tried were lost as well. A replay cannot find a
mistake in the specification itself.

### What causes it
Each variant changes one thing. Median error in m / worst seed / share of seeds worse than dead reckoning / mean pose coverage:

| Variant | x10 | x40 |
|---|---|---|
| as run | 6.5 / 87.2 / 45% / 88% | 93.2 / 129.8 / 95% / 81% |
| `oracle`: wrong candidates removed using truth | 4.2 / 22.2 / 5% / 97% | **4.4 / 21.4 / 5% / 97%** |
| `sure`: skip the update if null has the majority | 4.2 / 37.3 / 15% / 94% | **6.4 / 24.4 / 20% / 89%** |
| `no_pump`: updates may not raise heading variance | 12.7 / 30.9 / 50% / 80% | 10.8 / 59.5 / 55% / 66% |
| `no_heading`: updates move position only | 12.4 / 46.6 / 75% / 55% | 10.5 / 86.1 / 80% / 52% |
| `only_ci`: no spread of means in heading | 6.3 / 92.6 / 35% / 88% | 89.5 / 118.0 / 100% / 86% |
| `thin`: every 4th observation may correct | 4.6 / 21.9 / 10% / 97% | 12.6 / 23.5 / 60% / 98% |
| `none`: no covariance intersection | 17.8 / 59.7 / 85% / 28% | 54.4 / 157.5 / 80% / 23% |
| `sure_pump`: `sure` and `no_pump` | 5.2 / 21.0 / 25% / 93% | 6.0 / 25.3 / 15% / 91% |
| `none_sure`: `none` and `sure` | 4.6 / 25.0 / 5% / 41% | 5.6 / 28.9 / 5% / 47% |

- **Wrong matches are the root cause.** Without them, x40 is as good as x1 (4.4 against 4.1 m).
- **They enter through doubtful updates.** F1 moves the state by the weighted mean even when null has the majority,
  and does so again at the next step. Before the runs are lost, updates where null leads add 1.3 rad^2 of heading variance in the
  median seed and 29.6 in the worst. A uniform heading has 3.3, so the filter leaves the range where an EKF means anything.
- **Heading inflation makes it worse but is not the root.** Stopping it only gets back to dead reckoning.
- **Covariance intersection is not the root.** Without it, 80% still fail, and coverage falls to 23%.
- **The null is not generally dishonest.** On laps 2-3 at x40, before the error passes 30 m, steps that claim a match with
  probability 0.34 have one 38% of the time, and 0.65 has 70% (script `gate_honesty.py`). **On lap 1 it does
  overclaim:** 141 matches claimed, 4 real. That fits the occupancy prior's assumption that the map is already
  built, and 6 of 20 runs pass 30 m on lap 1.

**So the evidence points at one step of F1 (G3): the soft update when null has the majority.** It does not condemn single-Gaussian
filters in general, since `sure` and `oracle` are single-Gaussian too. The surveyed map does not show the
collapse (0.59 m at x40), probably because the prior there stays tight enough for the gate to reject look-alikes. I did
not test that reason.

**Untested hypothesis:** each doubtful update is reasonable alone, but one Gaussian cannot hold "probably nothing, perhaps
there" over many correlated steps. `thin` fits this, but it also makes four times fewer updates. F2 to F4 would test it.

### The candidate fix, tested on fresh worlds
`sure` was one of the variants tried on the gate seeds. I fixed its majority threshold before running it and tried no other.
Seeds 4100-4119, same four figures:

| Variant | x10 | x40 |
|---|---|---|
| dead reckoning, median | 11.2 | 11.2 |
| as run | 8.1 / 77.4 / 45% / 92% | 82.5 / 126.6 / 100% / 87% |
| `sure` | 6.0 / 24.8 / 15% / 95% | 7.8 / 15.8 / 25% / 93% |
| `thin` | 5.6 / 11.0 / 0% / 98% | 11.8 / 25.3 / 65% / 98% |
| `oracle` | 5.7 / 11.6 / 10% / 98% | 5.7 / 11.5 / 0% / 98% |

`thin` beats `sure` at x10 and loses to it at x40, where it is no better than dead reckoning. On the gate seeds `sure` changes nothing at x1 (4.1 m, 5%), and at x4 cuts the worst seed from 64.4 to 22.5 m.
It is a **candidate, not a validated fix**: one threshold, one path shape, simulated descriptors, my code rather than
`src/`, and still a 15 to 25% failure rate. If F1 changes, rerun the gate and keep these runs on record as the first result.

## 5. Not checked
- Why gated top-1 loses to dead reckoning on more than half the seeds at x10 and x40. Its false associations (16.6% and 70.8%) are
  suggestive, not a tested cause.
- The published confidence intervals and report columns not listed in section 2.
- Real data, other path shapes, or a different descriptor model.
- Whether F2 to F4, which can hold several hypotheses, avoid the collapse. This result is a reason to test them early.
- The `entry`, k = 50 and gated chains were re-scored but not replayed.
- `gate_fresh_*` worlds have 3 laps; the gate cuts 3 from a 4-lap world. The unchanged method behaves alike on both.
