# Notes for AI assistants working in this repo

This is a learning project: the owner is building advanced-ML skills by doing. Explain
non-obvious decisions in plain terms, and prefer teaching over doing large pieces silently.

Rules (from the project plan):

1. One working vertical slice at a time; finish and test a milestone before starting the next.
2. Keep code simple: Python, NumPy, PyTorch, few dependencies, no framework layers.
3. Baselines before optimisation: exact dedup is the baseline MinHash must beat.
4. Record every experiment with `dedupbench.reproducibility.RunRecord`.
5. Scope is frozen per release; new ideas go to `docs/FUTURE_WORK.md`.

Before finishing any change, `make check` must pass (ruff, ruff format, mypy strict, pytest).
Never commit data, model weights or experiment outputs.
