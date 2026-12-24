# DeadRecall

Research testbed: can retrieval memory act as a position sensor for a drifting robot?
Read `PROJECT.md` for the spec and `.agent/STATE.md` for where things stand.

- Setup: `uv sync`. Check: `make check`. Use `uv run python`, never the system Python.
- `src/deadrecall/contracts.py` belongs to the lead. Ask before changing it.
- Nothing in `memory/` or `estimation/` may see ground truth.
- Never tune, fit or look at a `heldout` item in `configs/splits.yaml`.
- Every reported number needs a config, seed, commit and raw log. Report failures and worst seeds.
- Keep unit tests under a minute in total. Use at most 4 processes: the machine is shared.
- Small commits with tests passing. No datasets or secrets in git. Do not push.
