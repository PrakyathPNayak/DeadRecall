# Works under both GNU make and just: plain recipes only, no variables or .PHONY.
check: lint test

lint:
	uv run ruff check src tests experiments

test:
	uv run pytest -n 4

demo:
	uv run python -m deadrecall.arena.demo

reproduce:
	uv run python -m deadrecall.arena.reproduce
