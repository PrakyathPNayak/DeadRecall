# Why the online mixture gets lost (Phase 1, exploratory)

**Trace:** `experiments/diagnose_online.py` at `96b9061` (round 1) and `d3a78b9` (round 2), on the
worlds, calibration and settings of gate run `phase1_online/20261225T015819_9d0941d`, tuning seeds
1000-1019. Raw rows: `runs/diagnose_online/`. Not gate rows, and not a proposed method: "quiet lap 1"
uses the known length of a lap.

RMSE over the run in metres, median (worst seed). "Lost" counts seeds whose heading standard deviation
passes 0.5 rad. Dead reckoning: 10.4 (36.2).

| Lap 1 | Map | Correlation | x10 | Lost | x40 | Lost |
|---|---|---|---|---|---|---|
| used | own | ci (the gate row, reproduced exactly) | 6.5 (87.2) | 17 | 93.2 (129.8) | 20 |
| quiet | own | ci | 6.5 (45.4) | 17 | 64.0 (103.3) | 20 |
| used | true | ci | 25.2 (140.1) | 12 | 71.9 (142.0) | 20 |
| used | own | none (gate extra row) | 17.8 (59.7) | not measured | 54.4 (157.5) | 0 |
| **quiet** | **own** | **none** | **4.6 (23.2)** | **0** | **4.2 (24.7)** | **0** |
| quiet | true | ci | 2.5 (13.3) | 0 | 2.9 (101.7) | 11 |
| quiet | true | none | 2.5 (13.3) | 0 | 2.6 (13.3) | 0 |

## Reading

**Superseded in part.** The re-score (`reports/review/phase1_gate.md`, section 4) shows that wrong matches
are the root cause: with them removed using truth, x40 is fine with "ci" left on (4.4 m). Covariance
intersection is how the damage spreads, not a second root cause. My first reading was:

1. **Wrong matches while the map is incomplete.** In lap 1 the right place is not in memory, but its
   look-alikes are.
2. **Covariance intersection.** With everything else equal, "ci" loses the heading and "none" does not.
   A position fix makes it divide the whole prior covariance by a weight below 1, heading included.

The lead's first explanation, cause 1 alone, was refuted by round 1.

**"none" is not the fix.** It counts the filter's own evidence twice: in the gate its NEES at x10 was
162 where 1 is honest. The calibration of "quiet, none" was not measured. The quiet lap is not
available to a real robot either.

## Gated top-1: why it loses its advantage at x10 and x40

Round 3, run at `e027756`. "Right matches only" drops a query's result when its best match is more than
3 m from the truth. That uses ground truth, so it is a test of the cause and not a method.

| Gated top-1 | x10 | x40 |
|---|---|---|
| as run (the gate row, reproduced) | 14.6 (31.9) | 13.1 (36.4) |
| right matches only | 5.3 (18.7) | 5.4 (16.8) |

**Wrong best matches that pass the gate are the cause.** Without them it beats dead reckoning's median
of 10.4 m in both conditions.
