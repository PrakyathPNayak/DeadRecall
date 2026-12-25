# Skeptic's score of the third and last Phase 1 gate

**Scope:** `phase1c_online/20261225T043705_dee438d` and `phase1c_prior_map/20261225T044435_dee438d` (480 runs each),
seeds 1200-1219. Scores come from the raw files, with code that imports nothing from `deadrecall.arena`.
**My verdict was not blind.** The subject of commit `514f61d` ("every rule holds, re-score pending") appeared when I merged `phase1`.
I had not opened `reports/GATE3.md` or DECISIONS row 35 when I committed the rules script and its result (`ea3a9ef`).

**Reproduce:** `sh reports/review/scripts/run_gate3.sh <phase1 worktree's runs folder> <first gate's runs folder> <scratch folder> <F2's development rows, f2.jsonl>`
(three processes, about 35 minutes; I ran its later steps separately and have not rerun it from end to end). Raw output is in `reports/review/logs/gate3_*.txt`; line 1 is the commit. No seed from 2000 up was used.

## Verdict: the gate passes. Every rule holds

Paired medians in m, with the exact interval (6th to 15th of 20 values).

| Rule | Verdict | Evidence |
|---|---|---|
| 1. x1, x4, x10: F2's interval below zero | Holds | -4.1 [-6.7, -2.7], -4.0 [-6.0, -2.8], -3.8 [-6.6, -2.6] |
| 2. x40: median below zero, interval not all above | Holds, and more | -4.0 [-6.3, -2.5]: here the whole interval is below zero |
| 3. F2 fails on no more seeds than gated top-1 | Holds | Of 20: 0 against 7, 0 against 5, 1 against 16, 1 against 15 |
| 4. F2's mean pose coverage at least 85% | Holds | 98.6, 98.6, 98.7 and 98.7%; worst seed 90% |
| 5. Ungated mean and top-1 worse than dead reckoning at x4, x10, x40 | Holds | 69 to 82 m worse, every interval above zero |
| 6. Cause of gated top-1's loss | Not part of this gate | Settled on the tuning seeds, confirmed in my second review |
| 7. Surveyed map: F2's interval below zero | Holds | -9.3, -9.3, -8.4 and -8.4 m, no failures |
| 8. x10 and x40: F2 fails on fewer seeds than F1 | Holds | 1 against 3, and 1 against 6. x10 is the thinnest margin |

- **The interval method decided nothing.** All rules hold with the bootstrap too.
- **F1 would have failed again:** its coverage at x40 is 81%, against 80% at the second gate.
- **These seeds were kinder than the earlier ones.** Dead reckoning's worst seed was 36.2, then 24.8, now 19.7 m, and F1's failures at gate 2 (2, 3, 6, 10) are 0, 0, 3, 6 here. Rules 3 and 8
  are paired, so they stand, but F2's worst seeds and coverage are probably flattering: its worst x40 seed was 19.6 and 12.5 m on the studied blocks, against 8.8 m here.
- **Drawing 20 seeds with replacement from these 20,** 88% of such gates pass every online rule. Rule 8 causes nearly all the misses.

## 1. Integrity and numbers: both survive

- All 960 runs are present and `ok`, first attempt, commit `dee438d`, clean tree. None differ from the settings sheet.
- Paired methods saw the same world (one log, odometry, map and calibration, as in the earlier gates).
- **Rules before code: yes.** Rules `2a14931`, 03:42:20. First F2 commit `045e7f7`, 03:53:10. Gate runs from 04:37:07. The sheet changed once afterwards, to exact
  intervals (`2d0b784`, 04:03:13). F2's first development rows were complete at 04:02:06, so git cannot show that nobody had seen them. It does not matter: see above.
- The `_best` change was made in the same commit as the rules, so before F2 but not in an earlier gate. It affects what rule 4 measures; section 2 tests by how much.
- **The F2 settings are the first ones recorded.** The first saved row and the gate use the same values; the defaults in `gaussian_sum.py` never changed after its first commit.
  Five configurations were run online on 1000-1019 and 1100-1119. Eleven minutes separate the rules from the first F2 commit, and unsaved trials in that time cannot be excluded.
- I found no earlier saved run, row or log with seeds 1200-1219 in any worktree here.
- **Numbers:** 608 published values in 48 cells, no mismatch beyond rounding. p95 and "updates accepted" are still unlabelled (note).

## 2. Attacking F2

**Does it use anything it should not? I found nothing.** Replaying all 80 F2 runs through `src/`, given only the log and the calibration samples, reproduces every logged pose and
covariance exactly. I also wrote the whole online chain again from its documentation, sharing only the fitted appearance ratio: all 80 runs agree in error to 1e-6 m, so there is no
coding slip against the documented method. The rule receives the prior, the measurement and the distance travelled. My leak and look-ahead tests run every registered fusion rule, F2 included, and pass.

**Is the coverage honest, or bought with vagueness? Honest at 95%, but too cautious.** Online, seeds 1200-1219:

| | Error, m | Position sd, m | Inside 50 / 80 / 95% | Log density of the true position |
|---|---|---|---|---|
| x10, F2 | 4.9 | 6.1 | 74 / 91 / 99% | **-4.97** |
| x10, F1 | 5.4 | 5.9 | 65 / 85 / 94% | -6.63 |
| x40, F2 | 5.4 | 6.9 | 73 / 92 / 99% | **-5.16** |
| x40, F1 | 7.3 | 6.2 | 49 / 70 / 81% | -6.30 |
| dead reckoning | 9.5 | 10.4 | 52 / 80 / 94% | -6.07 |

- **Vagueness did not buy the result.** The log density charges for width as well as for error, and F2 has the best value in both conditions. Its position sd is at least a third
  smaller than dead reckoning's and only slightly larger than F1's. F1's low value at x10 is mostly one seed (-36.35); without it
  F1 is at about -5.07, so there the two are nearly equal.
- **It is underconfident (should fix the wording).** An honest 50% region would hold 50% of steps, not 73%. Say "conservative", not "calibrated". F1 shows the same at x1 and x4, so
  the likely source is covariance intersection and not F2.

**Does the new `_best` flatter F2? The mean by about one point, the worst seed by more; no rule depends on it.** Scoring the heaviest branch alone gives a mean of 98% at x10 and x40 (99% as reported), but the worst seed falls
from 92 to 77% at x10 and from 93 to 86% at x40. The whole mixture, scored by its own densest region, gives 99 and 98%, worst seed 89 and 87%. On studied seeds I also ran the
loop with the old rule, so that memory stored the narrower covariance. Coverage was then 97 and 96% at x40 and 98 and 93% at x10, against
98, 97, 98 and 95% as built, with the same number of failures. The change is neutral for F1, which has one branch, and it is the more honest report.

**Which part of F2 does the work? Both, together.** F2 adds two things to F1: several branches, and counting repeated looks once (`look_length`). Online at x40, seeds 1000-1019 and 1100-1119, median error in m,
failures of 20, and mean coverage (`gate3_parts.txt`, `gate3_online_variants.txt`):

| | Looks counted once | Every look counts |
|---|---|---|
| Many branches | **5.6, 5.8; 3 and 1; 98, 97%** (F2 as built) | 8.9, 8.8; 10 and 10; 82, 85% |
| One branch | 10.4, 9.2; 1 and 0; 92, 94% | 7.0, 11.0; 5 and 11; 85, 71% |

Branches without the look discount fail half the time. The discount without branches is safe but gains nothing over dead reckoning (10.4 and 9.3 m), probably because at 0.5 m per look a match must beat null 63 to 1 to win in one step.

## 3. Your guess about `_reduce`: confirmed

On the surveyed map at x10, F2 is less exact than F1 (1.08 against 0.29 m at the gate). I rewrote `_reduce`, checked that my version gives the same results to the printed digits, and changed only whose pose a merged group keeps.
Median error in m, seeds 1000-1019 and 1100-1119. (In the log, F1 on the first block shows a gap to the logged run: that log is the older, plain F1.)

| Surveyed map | As built | Weighted mean pose | Match child's pose | `look_length` 0 | F1 |
|---|---|---|---|---|---|
| x10 | 1.07, 1.08 | 0.36, 0.37 | **0.24, 0.25** | 0.28, 0.29 | 0.29, 0.30 |
| x40 | 0.98, 1.02 | 0.72, 0.74 | **0.53, 0.53** | 0.58, 0.61 | 0.56, 0.58 |

- **Mechanism:** a look counts for only 0.5 m of the 3 m look length, so a match gets a sixth of its log evidence per step and its child starts lighter than the null child. The two poses are close, so they
  merge, and the null child's uncorrected pose is kept in 97% of the merges that hold a match child at x10. `look_length` 0 removes the error as well, which supports the same account. **It is not a fix:** online, the same setting brings the failures back (section 2).
- **It also makes F2 overconfident there:** at x10 only 12% of steps are inside the 50% region, and 90% inside the 95% one. No rule tests coverage on the surveyed map.
- **It matters little online**, where the error is several metres. With the weighted mean pose, on the same two blocks, medians are 4.1 and 5.8 m at x10 (5.3 and 5.3 as built) and 4.8 and 5.6 m at x40 (5.6 and 5.8).
  Failures go from 2, 1, 3, 1 to 1, 2, 1, 2: no clear change.
- **Do not switch to the match child's pose without a test online.** It favours the match even when null is heavier, which is how F1 first failed. Turning merging off gives a worse median everywhere, probably because the 30-branch cap fills with near-copies.

Severity: should fix before F2 is used with a good map. It does not affect this gate.

## 4. What do three attempts cost?

**Little for "F2 beats dead reckoning", more for everything else.**

- Each gate used fresh seeds, so a lucky pass has at most three times its single chance. A method no better than dead reckoning passes rule 1 in one condition with chance 2.1%, and in any of three gates with
  chance at most 6.1%. F2 did much better than pass: it lost on 0, 0, 1 and 1 of 20 seeds. The sign test gives p at most 4e-5, or 1.2e-4 after multiplying by three.
- **F2 did not fall back on unseen seeds**, as a lucky choice would. The share of dead reckoning's median error it removes, on 1000s, 1100s and gate 3: 49, 43, 49% at x10 and 46, 38, 43% at x40.
- **Against F1 the evidence is weaker.** At x40 F2 wins on 18 of 20 seeds (p 1.2e-3 after correction) and at x10 on 16 (p 0.035). At x1 and x4 there is no meaningful difference.
- **What the correction does not cover:** the rules were rewritten after each failure, by people who had seen the results. The worlds, path, descriptors and noise model stayed the same, so three gates test one simulator three
  times. The four conditions share odometry, so there are 20 independent seeds, not 80.

**May be claimed:**
1. In this simulator, on 20 unseen seeds, F2 with memory it wrote itself has a median position error of 4.5, 4.9, 4.9 and 5.4 m, against 9.5 m for dead reckoning. That removes
   52% [25, 64], 48% [29, 55], 49% [31, 62] and 43% [24, 51]. "At least half", as H1 asks, is not shown.
2. It is rarely worse than dead reckoning: 2 of 80 runs. With 1 of 20 at x40, the true rate may be as high as 25% (30% after correction).
3. F2 as a whole removed the failure at x40, where F1 failed on coverage on two sets of seeds. It needs both its parts: several hypotheses, and counting repeated looks once. (The split is shown on studied seeds only.)
4. It took three designs and three gates, and the first two failed. All three must be reported together.

**May not be claimed:**
- "Pilot A's ordering is reproduced online", without qualification. Pilot A's own mixture filter failed the first gate, gated top-1 is **worse** than dead reckoning at x10 and x40 (+3.6 m each, both intervals above zero), and ungated top-1 and mean are far worse
  at x1, where the pilot had them best.
- "Calibrated". It is conservative online and overconfident on the surveyed map at x10.
- That holding several hypotheses is enough by itself.
- That F2 improves on F1 at x1 or x4, or that it is more exact with a good map.
- Anything about real data, other paths or other descriptors. The filter is given the simulator's true noise model: dead reckoning's NEES is 1.0. A mismatched model is untested.

## 5. Against the lead's reading

I opened `reports/GATE3.md` after committing sections 1 to 4 (`b0bcc17`); since then I have only reworded, and added the percentages in claim 1. **We agree on every rule and on every number I compared.** Its limits are fair. I would add:
- its average NEES of 0.4 to 0.5 is the median step; the mean step gives 0.59 to 0.61 (script `gate3_nees.py`). Both say F2 is too cautious;
- gated top-1 is significantly worse than dead reckoning at x10 and x40, unlike Pilot A;
- the filter is given the simulator's true noise model.

## 6. Not checked
- An independent rewrite of the surveyed-map half. There I rewrote `_reduce` only.
- The published recall and relative-error columns, and NEES bounds.
- Whether a corrected `_reduce` passes the gate. There is no fourth gate, so it would need its own test.
