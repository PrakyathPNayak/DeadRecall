# Skeptic's score of the second Phase 1 gate

**Scope:** `phase1b_online/20261225T032343_467f1a9` (560 runs) and `phase1b_prior_map/20261225T033254_467f1a9`
(480 runs), seeds 1100-1119. Scores come from the raw files, with code that imports nothing from
`deadrecall.arena`. I wrote this verdict before opening `reports/GATE2.md`, but the lead's message had
already told me his result. No held-out seed was used.

**Reproduce:** `sh reports/review/scripts/run_gate2.sh <second gate's runs folder> <first gate's runs folder> <scratch folder>`
(two processes, about 8 minutes). Raw output is in `reports/review/logs/gate2_*.txt`; line 1 is the commit.

## Verdict: the gate fails, on rule 4 only

| Rule | Verdict | Evidence |
|---|---|---|
| 1. x1, x4, x10: mixture's interval below zero | Holds | -4.5 [-5.8, -3.8], -4.7 [-5.4, -3.5], -3.5 [-4.7, -0.4] m. **x10 depends on the interval method**, below |
| 2. x40: median below zero, interval not all above | Holds, weakly | -0.8 [-3.8, +2.7] m; accepts 3.5% of updates (mean over seeds) |
| 3. Mixture fails on no more seeds than gated top-1 | Holds | Of 20: x1 2 against 6, x4 3 against 5, x10 6 against 9, x40 10 against 16 |
| 4. Mixture's mean pose coverage at least 85% | **Fails at x40** | 96.0, 95.8, 87.3 and **80.3%** |
| 5. Ungated mean and top-1 worse than dead reckoning at x4, x10, x40 | Holds | 68 to 80 m worse, on 20 of 20 seeds each |
| 6. Gated top-1's loss has a tested cause | Holds | Repeated with my own chain, section 1 |
| 7. Surveyed map: mixture's interval below zero | Holds | -9.1, -9.1, -9.0 and -8.7 m, no failures |

By the rules as written, the next step is a filter that holds several hypotheses (F2).

**Four limits on this table:**
- **Rule 1 at x10 is fragile.** It holds with the project's bootstrap. The exact interval for a median of 20 (6th to 15th sorted value) is
  [-4.7, +0.3] and includes zero; the mixture is better on 14 of 20 seeds. x1 and x4 hold either way.
- **Rule 2 does not show a benefit at x40.** The mixture is worse than dead reckoning on 10 of 20 seeds.
- **Rule 4's margins are smaller than the seed noise.** Resampling seeds gives [70%, 90%] at x40 and [77%, 96%] at x10. The rule
  is about the mean, so x40 fails, but neither that failure nor the x10 pass is sharp. That is no reason to rerun on new seeds until it passes.
- **Rule 4 alone would accept a useless filter (note for the next gate).** At x40 the plain rule reaches 86%, with a 73 m median
  error and 100% failures, because its covariance is huge. Rule 3 catches it (20 failures against 16). Keep the two together.

## 1. Integrity and numbers: both survive

- All 1040 runs are present and `ok`, first attempt, commit `467f1a9`, clean tree, 3775 steps. None differ from the settings sheet.
- Paired methods saw the same world: one log per condition and seed, one odometry per seed, one map per condition and seed, one
  calibration per condition.
- **The rules came first.** Every run records commit `467f1a9`, which already contains all seven rules (committed 03:15:20; the first
  run file is from 03:23:45). The one edit between the draft (`e027756`) and the final rules made them stricter.
- I found no other saved run folder with seeds 1100-1119 in any worktree here. I cannot rule out runs that were deleted.

**Numbers:** 52 condition x method cells against the published reports, with no mismatch beyond rounding. Interval ends agree to 0.05 m.
The published p95 is still the 19th of 20 values, and "updates accepted" is still a median over seeds; neither is labelled (note).
Coverage is now a mean with the worst seed, as I asked.

**Rule 6:** on the first gate's seeds, my own gated chain matches the logs to 5e-7 m at every step. Skipping updates whose best match is
wrong, by truth, takes the median from 14.6 to 5.3 m at x10 and from 13.1 to 5.4 m at x40, and failures from 55 to 5% and from 70 to 10%.
Wrong matches that pass the gate are the cause. This closes the open point in my first gate review.

## 2. Why is coverage low at x40?

**A large minority of seeds, not one or two.** The median seed has 93%. Nine of 20 are under 85%, and three under 50% (1104 and 1116 33%,
1117 46%). The worst two must be dropped before the mean passes 85%.

**Trusted wrong matches cause it.** I replayed F1, skipping only the updates led by a wrong place, using truth:

| x40 | Median, m | Worst, m | Fail | Mean coverage |
|---|---|---|---|---|
| as run | 8.4 | 25.9 | 50% | 80% |
| wrong-led updates skipped | 6.2 | 18.3 | 20% | 95% |
| dead reckoning | 9.3 | 24.8 | | 93% |

Seven of the nine low seeds then rise above 85%. The other two do not:
- 1109 goes from 53 to 82%, the level of dead reckoning. Wrong matches cost most of it, and drift the rest.
- 1112 gets **worse**, from 67 to 41%. Dead reckoning covers only 16% there, so on that seed even wrong-led updates helped.

**It is not the first gate's failure.** There, doubtful updates inflated the heading variance (median +37 rad^2 at x40). Here that is gone
(-0.006). Now a few accepted wrong updates turn the heading, and the estimate leaves its region later. So 58% of the steps outside belong to
spells that began on an odometry-only step; counting onsets alone would have blamed odometry. Badly stored entries play almost no part.

**The odds are not too bold on average, so a higher threshold is not the obvious cure.** At x40, F1 gives its trusted matches 65%, and
76% are right. The errors are bunched by seed: on 1104, 1109, 1116, 1117 and 1118, accepted updates were led by a right place 22 times and a wrong
one 157 times.

**The low seeds are lost on laps 2-3, after a poor lap 1** (script `gate2_details.py`). Lap 1 has only 26 accepted updates over all 20 seeds, though every one
is wrong. The low seeds start lap 2 with a median error of 11.2 m, against 3.6 m for the others. My reading: once a run is that far off, look-alikes near
the wrong estimate fit better than the true place, and one Gaussian has nothing to return to. That supports trying F2. It does not prove F2 will work.

## 3. The two worst seeds

- **x10, seed 1109 (35.3 m):** drift had put it 17 m off by the end of lap 1, already outside its region, so on lap 2 F1 kept the true places as
  candidates but did not trust them, and from 776 s it accepted look-alikes 20 to 31 m away, which turned the heading by up to 0.7 rad.
- **x40, seed 1114 (25.9 m):** it tracked well until about 1000 s, then stopped trusting matches and drifted to 11 m; between 1264 and 1356 s it
  accepted a run of look-alikes 5 to 17 m away, which turned the heading by about 0.3 rad, and it never recovered.

In both, retrieval still offered the right place on part of lap 2: 34 to 71 of 120 queries a minute for 1109, and 11 to 28 for 1114.

## 4. Against the lead's reading

I opened `reports/GATE2.md` after committing the above. We agree on every rule and on every number I compared. I tested one further claim there, that the F1
change is confirmed on unseen seeds. **It survives.** New rule minus plain rule, paired by seed (script `gate2_fix.py`):

| x1 | x4 | x10 | x40 |
|---|---|---|---|
| 0.0, same on all seeds | +0.02 [-0.01, +0.07] m | -0.6 [-6.1, -0.2] m, better on 18 of 20 | -57 [-87, -29] m, better on 19 of 20 |

**It has a cost the summary omits:** the worst x10 seed, 1109, is one the new rule made worse: 35.3 m
and 27% coverage, against 10.9 m and 91% with the plain rule (gated top-1: 10.2 m). At the start of lap 2,
two updates where null still led took the plain rule's error from 16.7 to 11.9 m. Matches then won the majority, and the error was 0.2 m five seconds later.
The new rule skipped those first updates and stayed 16.6 m off. This is the timidity that `PHASE1.md` lists as a known risk.
The rule that prevents the collapse also prevents some recoveries.

## 5. Not checked
- Whether another threshold, or F2, would pass. I tried neither.
- NEES, recall and relative-error columns of the published reports.
- Real data, other path shapes, or another descriptor model.
