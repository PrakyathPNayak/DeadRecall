# State

**Updated:** 2026-12-24, end of Phase 0.

## Now
Phase 1: world, memory, estimator and arena build in parallel worktrees from `main`.

## Next
1. Merge world, memory and estimator, then have arena run the gate experiment.
2. Skeptic: adversarial tests, then an independent re-run of the gate table.
3. Lead: check the gate, update this file, and give the human the numbers.

## Blocked
Nothing. Watch the disk: 44 GB free (see `configs/data/storage.yaml`).

## How to resume
Read PROJECT.md, DECISIONS.md, IDEAS.md and PHASE1.md. `uv sync`, then `make check`.
