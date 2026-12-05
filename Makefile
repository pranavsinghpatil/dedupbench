# Shortcuts for the commands you'll run most. Each one is a thin wrapper
# around `uv run ...`, so you can always run the underlying command directly.
.PHONY: setup lint format typecheck test check

setup:      ## Create the virtualenv, install deps, install git hooks
	uv sync
	uv run pre-commit install

lint:       ## Find style problems and likely bugs
	uv run ruff check .

format:     ## Auto-format the code
	uv run ruff format .
	uv run ruff check --fix .

typecheck:  ## Check type hints
	uv run mypy

test:       ## Run the test suite with coverage
	uv run pytest

check: lint typecheck test  ## Everything CI runs
	uv run ruff format --check .
