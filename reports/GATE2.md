# Second Phase 1 gate: failed on rule 4

**Trace:** commit `467f1a9`, clean; seeds `gate2` 1100-1119, run once; 0 of 1040 runs crashed. Raw logs in the
`phase1` worktree: `runs/phase1b_online/20261225T032343_467f1a9` and
`runs/phase1b_prior_map/20261225T033254_467f1a9`. Pass rules: `.agent/PHASE1.md`, "Second gate".
Re-scored by the skeptic from the raw logs: same verdict, no mismatch (`reports/review/phase1_gate2.md`).

Online half, the mixture. RMSE in metres. Dead reckoning: median 9.3, worst 24.8 (seed 1112).

| | x1 | x4 | x10 | x40 |
|---|---|---|---|---|
| Median (worst seed) | 5.8 (16.6, 1112) | 5.9 (16.1, 1112) | 7.3 (35.3, 1109) | 8.4 (25.9, 1114) |
| Minus dead reckoning, paired | -4.5 [-5.8, -3.8] | -4.7 [-5.4, -3.5] | -3.5 [-4.7, -0.4] | -0.8 [-3.8, 2.7] |
| Worse than dead reckoning | 2/20 | 3/20 | 6/20 | 10/20 |
| Same, gated top-1 | 6/20 | 5/20 | 9/20 | 16/20 |
| Pose coverage, mean (worst seed) | 96% (60%) | 96% (61%) | 87% (27%) | **80% (33%)** |
| Updates accepted | 32% | 17% | 14% | 4% |

| Rule | Result |
|---|---|
| 1. x1, x4, x10 intervals below zero | holds |
| 2. x40 median below zero, interval not entirely above | holds, narrowly |
| 3. No more failures than gated top-1 | holds |
| 4. Mean pose coverage at least 85% everywhere | **fails at x40: 80%** |
| 5. Ungated mean and top-1 worse than dead reckoning at x4, x10, x40 | holds, 20/20 seeds each |
| 6. Cause of the gated top-1 loss | settled earlier, on the tuning seeds |
| 7. Surveyed map intervals below zero | holds, 0/20 failures |

**The F1 fix is confirmed on unseen seeds but is not enough.** The plain rule fails on 10/20 seeds at x10 and
20/20 at x40, against 6/20 and 10/20 with the fix. The gain is smaller than on the seeds the fix was
chosen on (x40: 39% of the median error removed there, 10% here).

**What the re-score adds.**
- Rule 1 at x10 is fragile: the exact interval is [-4.7, +0.3]. Rule 2 shows no benefit at x40.
- Low coverage at x40 comes from 9 of 20 seeds and is caused by accepted wrong matches. Without them it is
  95%. Heading variance no longer grows as it did at the first gate.
- The new rule has a cost. Seed 1109 at x10 ends at 35.3 m, against 10.9 m with the plain rule, because
  it skips two updates that started the recovery.

**Next, as the rules say:** a filter that holds several hypotheses (F2), before any other Phase 2 idea.
Seeds 1100-1119 are now studied seeds and cannot confirm it.
