# State

**Updated:** 2026-12-24, during Phase 1. Integration branch: `phase1`.

## Now
- Memory: done and tested (exact index, K0-K5, M0, encodings). Pilots B and C reproduced, see
  `reports/PILOTS_BC.md`.
- World, estimator and arena are building in their own worktrees.

## Next
1. Review and merge those three into `phase1`, then run the gate experiment (Pilot A).
2. Skeptic: review the contracts (no second look yet), adversarial tests, then an independent
   re-run of the gate table and of Pilot B.
3. Lead: check the gate, move `main`, update this file, and give the human the numbers.

## Blocked
Nothing. Watch the disk: 38 GB free (see `configs/data/storage.yaml`).

## How to resume
Read PROJECT.md, DECISIONS.md, IDEAS.md and PHASE1.md. `uv sync`, then `make check`.
