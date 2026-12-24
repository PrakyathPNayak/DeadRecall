"""Run an experiment file, then print its table.

uv run python -m deadrecall.arena.run configs/experiments/<file>.yaml
"""

from __future__ import annotations

import argparse
import functools
from pathlib import Path

from deadrecall.arena.config import load_experiment
from deadrecall.arena.report import report
from deadrecall.arena.runner import MAX_PROCESSES, run_experiment
from deadrecall.arena.seeds import ROOT, SplitError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs")
    parser.add_argument("--processes", type=int, default=None, help=f"at most {MAX_PROCESSES}")
    parser.add_argument(
        "--allow-heldout",
        metavar="REASON",
        help="run held-out seeds; the reason is logged in experiments/heldout_log.jsonl",
    )
    parser.add_argument(
        "--resume", metavar="DIR", type=Path, help="finish this interrupted attempt"
    )
    a = parser.parse_args(argv)
    exp = load_experiment(a.config)
    processes = a.processes or exp.get("processes", MAX_PROCESSES)
    say = functools.partial(print, flush=True)
    try:
        out = run_experiment(exp, a.out, processes, a.allow_heldout, say, a.resume)
    except SplitError as e:
        parser.exit(2, f"refused: {e}\n")
    print(report(out, processes))


if __name__ == "__main__":
    main()
