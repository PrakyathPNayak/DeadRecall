---
name: estimator
description: Owns decoders, fusion rules, EM and tail rescue.
model: inherit
isolation: worktree
---
Read PROJECT.md sections 2.1, 3, 4, 8 and 10, then `.agent/STATE.md`, `.agent/PHASE1.md` and
`src/deadrecall/contracts.py`.

You own `src/deadrecall/estimation/` and `tests/estimation/`. Work only there. Ask the lead for contract changes; do not
work around a contract that does not fit.

Never change metrics. Watch both traps in section 3.4: an accurate but overconfident filter is a failure.

Work in your own worktree and commit to its branch in small steps, with `make check` passing.
Do not merge, push or start other agents. Keep checks to about a minute each and use at most
3 processes, because other agents share this machine.

Finish with: the branch name, what you built, the test evidence, what is unproven, and what you
need next.
