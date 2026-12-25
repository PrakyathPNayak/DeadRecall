# Third and last Phase 1 gate: passed

**Trace:** commit `dee438d`, clean; seeds `gate3` 1200-1219, run once; 0 of 960 runs crashed. Raw logs in the
`phase1` worktree: `runs/phase1c_online/20261225T043705_dee438d` and
`runs/phase1c_prior_map/20261225T044435_dee438d`. Rules: `.agent/PHASE1.md`, "Third gate".
Re-scored by the skeptic from the raw logs: same verdict on every rule, no mismatch
(`reports/review/phase1_gate3.md`). It was not blind: a commit subject gave my reading away. This is the third attempt: gates 1 and 2 failed (`GATE1_DIAGNOSIS.md`,
`GATE2.md`). The method changed after each, and each used new seeds.

Online half. RMSE in metres. Dead reckoning: median 9.5, worst 19.7 (seed 1205).

| | x1 | x4 | x10 | x40 |
|---|---|---|---|---|
| F2 median (worst seed) | 4.5 (9.4, 1206) | 4.9 (7.8, 1200) | 4.9 (11.3, 1217) | 5.4 (8.8, 1200) |
| F2 minus dead reckoning, paired, exact interval | -4.1 [-6.7, -2.7] | -4.0 [-6.0, -2.8] | -3.8 [-6.6, -2.6] | -4.0 [-6.3, -2.5] |
| F2 worse than dead reckoning | 0/20 | 0/20 | 1/20 | 1/20 |
| Same, F1 | 0/20 | 0/20 | 3/20 | 6/20 |
| Same, gated top-1 | 7/20 | 5/20 | 16/20 | 15/20 |
| F2 pose coverage, mean (worst seed) | 99% (90%) | 99% (90%) | 99% (92%) | 99% (93%) |
| F1 pose coverage, mean (worst seed) | 99% (90%) | 99% (90%) | 94% (33%) | 81% (27%) |

| Rule | Result |
|---|---|
| 1. x1, x4, x10 intervals below zero | holds |
| 2. x40 median below zero, interval not entirely above | holds; the whole interval is below zero |
| 3. No more failures than gated top-1 | holds |
| 4. Mean pose coverage at least 85% everywhere | holds, 99% |
| 5. Ungated mean and top-1 worse than dead reckoning at x4, x10, x40 | holds, 20/20 seeds each |
| 6. Cause of the gated top-1 loss | settled earlier, on the tuning seeds |
| 7. Surveyed map intervals below zero | holds, 0/20 failures |
| 8. Fewer failures than F1 at x10 and x40 | holds: 1 against 3, and 1 against 6 |

## What it does not show

- **Pilot A's ordering is not reproduced online without qualification.** Its own mixture filter collapsed at
  gate 1, and gated top-1 is 3.6 m *worse* than dead reckoning at x10 and x40. What passed is F2.
- **These seeds were kinder than earlier ones.** Dead reckoning's worst is 19.7 m here, against 36.2 and 24.8.
  F2's worst-seed and coverage figures are probably flattering.
- **Branches alone are not why it works.** On the 40 studied seeds at x40, F2 fails on 4. Without the discount for
  repeated looks it fails on 20. With the discount and one branch it fails on 1 but gains nothing.
- **The filter is given the simulator's true noise model.** A wrong one has not been tried.
- **Against F1 the evidence is weaker.** Corrected for three attempts, p is 0.001 at x40 and 0.035 at x10. Against
  dead reckoning it is at most 1.2e-4 everywhere.
- **H1 is still open.** F2 removes 49% [31%, 62%] of the median error at x10, and H1 asks for 50%.
- **The failure rate is not shown to be under 5%** (Phase 3 target). 1 of 20 is compatible with up to 25%.
- **F2 is too cautious online:** 99% coverage where 95% is honest, and its 50% region holds 73% of steps. Its
  position spread is still at least a third smaller than dead reckoning's. Reporting the whole belief instead of
  the heaviest branch adds about one point of mean coverage; no rule depends on it.
- **F2 is worse than F1 on a surveyed map at x10:** 1.1 m against 0.3, with 88% coverage (worst seed 68%),
  and at x40 1.0 against 0.6. Seen beforehand on studied seeds (DECISIONS row 34).
- One path shape and simulated descriptors. Nothing here is about real data.
- At x10 the lead over F1 is two seeds, which alone could be luck.
