# ADR 0001: Python tooling

**Status:** accepted · **Date:** 2026-12-05

## Context

The project must stay easy to maintain for one person learning as they build, and look
professional to reviewers. Tooling should catch mistakes early without adding ceremony.

## Decision

| Need | Choice | Why, in plain terms |
|---|---|---|
| Packages and virtualenv | **uv** | One fast tool for installing, locking and running. `uv.lock` pins exact versions so every machine (and CI) gets the same environment. |
| Project layout | **`src/` layout** | Forces tests to import the *installed* package, which catches packaging mistakes that a flat layout hides. |
| Lint + format | **ruff** | Replaces flake8, isort, black and more with one fast tool. Formatting is automatic, so style is never a discussion. |
| Types | **mypy (strict)** | Type hints document what functions take and return, and mypy checks them. Strict from day one is cheap; adding it later is expensive. |
| Tests | **pytest + coverage** | The standard. Coverage shows which code no test touches. |
| Local checks | **pre-commit** | Runs ruff and mypy before each commit, so CI rarely fails for style. |
| CI | **GitHub Actions** | Runs lint, types and tests on Python 3.11, 3.12, 3.13 for every push and PR. A green badge is evidence the code works. |
| Dependencies | **NumPy now; PyTorch in Milestone 3** | Only add a dependency when the code that needs it is written. |

## Consequences

- Contributors need uv installed (one command).
- Strict typing means a little more typing up front; in exchange, many bugs show up before running anything.
