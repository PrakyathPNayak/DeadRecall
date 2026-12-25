# State

**Updated:** 2026-12-25. Integration branch: `phase1`. `main` is at the end of Phase 1.

## Now
- Phase 1 has had three gates, each on new seeds. All three are reported.
  1. Not passed: online, the mixture collapsed at alias x40 (`reports/GATE1_DIAGNOSIS.md`).
  2. Failed on coverage at x40, after F1 learned to skip doubtful matches (`reports/GATE2.md`).
  3. With F2, a filter that holds several hypotheses, it **passed** (`reports/GATE3.md`).
     The skeptic's re-score agrees.
- There is no fourth gate. Studied seeds: 1000-1019, 1100-1119, and now 1200-1219. Held-out seeds
  (2000+) have never been run.

## Next
1. Fix F2's merge, which costs precision on a surveyed map (DECISIONS row 36). Confirm it on new seeds,
   with the rules written first.
2. Test F2 with a wrong noise model.
3. Make run logs smaller before Phase 2: about 6 MB a run now.
4. Phase 2 screening, starting with H2 (DECISIONS row 23 fixes its terms).
5. Before any novelty claim: read CROSS (2605.02227) and SSP-SLAM in full.

## Watch
- Disk: about 15 GB free. Raw gate logs are in `runs/` of the `phase1` and arena worktrees, not in git.
- F2 treats looks within 3 m of travel as one. The right value for real data is unknown.

## How to resume
Read PROJECT.md, DECISIONS.md, IDEAS.md and PHASE1.md. `uv sync`, then `make check`.
