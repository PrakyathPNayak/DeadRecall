"""Stub for ``make demo``: a robot with dead reckoning and DeadRecall side by side."""

import sys


def main() -> None:
    sys.exit(
        "The demo is not built yet (PROJECT.md section 12). It still needs:\n"
        "- a method worth showing, chosen after the Phase 1 gate\n"
        "- an animation of the true path, both estimates and the retrieved places\n"
        "Until then: uv run python -m deadrecall.arena.run configs/experiments/phase1_online.yaml"
    )


if __name__ == "__main__":
    main()
