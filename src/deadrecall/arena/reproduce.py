"""Regenerate everything listed in ``experiments/manifest.yaml``.

    uv run python -m deadrecall.arena.reproduce              # run again, then make the tables
    uv run python -m deadrecall.arena.reproduce --from-logs  # tables only, from the latest raw logs

Tables go to ``experiments/results/``. An entry is either a ``config`` for ``arena.run``, or a
``script`` with the arguments that ``run`` it and that print its ``table``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from deadrecall.arena.config import load_experiment
from deadrecall.arena.report import report
from deadrecall.arena.runner import MAX_PROCESSES, run_experiment
from deadrecall.arena.seeds import ROOT


def reproduce(
    entry: dict[str, Any], root: Path, runs: Path, from_logs: bool, processes: int
) -> str:
    if "config" in entry:
        exp = load_experiment(root / entry["config"])
        path = runs / exp["name"]
        if not from_logs:
            path = run_experiment(exp, runs, processes)
        return report(path, processes)

    def call(arguments: list[str]) -> str:
        command = [sys.executable, str(root / entry["script"]), *arguments]
        done = subprocess.run(command, cwd=root, check=True, stdout=subprocess.PIPE, text=True)
        return done.stdout

    if not from_logs:
        call(entry["run"])
    return call(entry["table"])


def main(argv: list[str] | None = None, root: Path = ROOT) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="names from the manifest; default: all")
    parser.add_argument("--from-logs", action="store_true")
    parser.add_argument("--processes", type=int, default=MAX_PROCESSES)
    a = parser.parse_args(argv)
    manifest = yaml.safe_load((root / "experiments" / "manifest.yaml").read_text())
    if unknown := set(a.only) - set(manifest):
        parser.error(f"not in the manifest: {sorted(unknown)}")
    results = root / "experiments" / "results"
    results.mkdir(exist_ok=True)
    broken = []
    for name in a.only or manifest:
        try:
            text = reproduce(manifest[name], root, root / "runs", a.from_logs, a.processes)
        except Exception as e:  # finish the others, then fail loudly
            broken.append(f"{name}: {type(e).__name__}: {e}")
            continue
        (results / f"{name}.md").write_text(text)
        print(f"wrote {results / name}.md", flush=True)
    if broken:
        parser.exit(1, "could not regenerate:\n" + "\n".join(broken) + "\n")


if __name__ == "__main__":
    main()
