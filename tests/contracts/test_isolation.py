"""Estimator-side code must not mention ground truth. The skeptic adds stronger, dynamic tests."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[2] / "src" / "deadrecall"
FILES = sorted([*SRC.glob("memory/**/*.py"), *SRC.glob("estimation/**/*.py")])


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(SRC)))
def test_estimator_code_never_touches_ground_truth(path):
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            names = {a.name for a in node.names}
            assert "GroundTruth" not in names, f"{path}:{node.lineno}"
            assert not (node.module or "").startswith(("deadrecall.world", "deadrecall.arena"))
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not a.name.startswith(("deadrecall.world", "deadrecall.arena"))
        if isinstance(node, ast.Name):
            assert node.id != "GroundTruth", f"{path}:{node.lineno}"
