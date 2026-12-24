# State

**Updated:** 2026-12-24, paused at the human's request for a review. No agent is running.
Integration branch: `phase1`. `main` is still at the end of Phase 0.

## Now
- On `phase1`, tested: memory, estimator, world. Pilots B and C are in `reports/PILOTS_BC.md`.
- Arena: finished but not merged. Branch `worktree-agent-ac38d12a480149364`, head `3563fbd`.
- Gate: stopped part-way and **not scored; nobody has looked at results**. Surveyed map: 586 of 600
  runs finished, 4 interrupted, 10 not started. Self-written memory: not started. Raw logs are in
  that worktree, `runs/phase1_prior_map/20261224T210852_3563fbd` (not in git).
- Skeptic: part-way. Branch `worktree-agent-a6fb6c0e01c21ab66`, head `50d9206`, plus two uncommitted
  scripts in `reports/review/scripts/`. No written report. Its open issues are the strict xfail
  tests in `tests/adversarial/`, and nobody has confirmed them. Its Pilot B check compared K3 and
  K4 with unequal tuning grids and must be rerun before it is used.

## Next
1. Decide on E2 **before scoring any gate run**: D3 with `place_prior: entry` gives a merged place
   the prior mass of one entry. That is the main mixture row on the surveyed map. If it is a bug,
   fix it, log it in DECISIONS.md and rerun that half.
2. Also settle E1 (null weight when the robot is surely at a known place), which concerns the
   occupancy prior used in the online half.
3. Merge arena, finish both halves of the gate, then have the skeptic finish its report and re-run
   the gate table.
4. Lead: check the gate, move `main`, update this file, and give the human the numbers.

## Blocked
Waiting for the human's review. Watch the disk: 38 GB free (see `configs/data/storage.yaml`).

## How to resume
Read PROJECT.md, DECISIONS.md, IDEAS.md and PHASE1.md. `uv sync`, then `make check`.
