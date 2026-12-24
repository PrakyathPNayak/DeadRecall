# State

**Updated:** 2026-12-24. Paused early in Phase 1 because the usage limit was reached.

## Now
Phase 0 is complete. The four Phase 1 builders were started, then stopped before finishing.
Any partial work is unreviewed, in `.claude/worktrees/agent-*` (check `git -C <worktree> status`).
Nothing from them is merged and no experiment has been run.

## Next
1. Start world, memory, estimator and arena again (agent types of those names now exist), each on
   its Phase 1 part in PHASE1.md. Branch from current `main`, which now includes K5 in IDEAS.md.
2. Review and merge world, memory and estimator, then have arena run the gate experiment.
3. Skeptic: review the contracts (no second look yet), adversarial tests, then an independent
   re-run of the gate table.
4. Lead: check the gate, update this file, and give the human the numbers.

## Blocked
Usage limit. Watch the disk too: 44 GB free (see `configs/data/storage.yaml`).

## How to resume
Read PROJECT.md, DECISIONS.md, IDEAS.md and PHASE1.md. `uv sync`, then `make check`.
