# DedupBench

[![CI](https://github.com/pranavsinghpatil/dedupbench/actions/workflows/ci.yml/badge.svg)](https://github.com/pranavsinghpatil/dedupbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A reproducible study of how training-data deduplication affects a small language model.**

> **Research question.** Does MinHash-based near-duplicate removal improve the quality of a
> small language model trained on a fixed compute budget, compared with exact deduplication
> and with no deduplication at all?

Large pre-training corpora contain many copies and near-copies of the same text. Removing them
is standard practice, but it costs compute and it is easy to assume it helps without measuring
it. DedupBench measures it, end to end, on a scale that runs on a laptop:

1. **Data pipeline**: load a small public text corpus and normalise it.
2. **Exact deduplication** (the baseline): drop documents whose normalised text hashes identically.
3. **MinHash + LSH** (the method under test): drop documents that are *nearly* identical.
4. **Training**: train the same small decoder-only Transformer on each version of the data, with
   the same compute budget and seeds.
5. **Evaluation**: compare validation perplexity, memorisation, data reduction and cost on a
   held-out set that never touches training data.

Negative results are results. If MinHash does not beat exact dedup here, the report says so.

## Status

🚧 **Milestone 0: project setup** is done. See the [roadmap](docs/ROADMAP.md) for what comes next.

| Milestone | Scope | Status |
|---|---|---|
| 0. Setup | Repo, tooling, CI, spec | ✅ |
| 1. Data pipeline + exact dedup | Baseline | ⏳ |
| 2. MinHash / LSH | Near-duplicate detection | ⏳ |
| 3. Model training | Small Transformer, 3 data variants | ⏳ |
| 4. Report | Results, limitations, reproduction | ⏳ |

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (a fast Python package manager).

```bash
git clone https://github.com/pranavsinghpatil/dedupbench.git
cd dedupbench
make setup   # creates .venv, installs deps, installs git hooks
make check   # lint + type-check + tests, the same checks CI runs
uv run dedupbench --help
```

## Repository layout

```
src/dedupbench/     library code (one module per pipeline stage, added per milestone)
tests/              pytest suite, mirrors src/
configs/            experiment configs (one file per run, committed)
data/               downloaded + processed datasets (git-ignored, regenerable)
experiments/        run records and metrics (git-ignored, regenerable)
docs/               spec, roadmap, learning notes, design decisions
```

## Engineering principles

These keep the project finishable and free of technical debt:

1. **One working vertical slice at a time.** Each milestone runs end to end before the next starts.
2. **Simple code.** Python, NumPy, PyTorch, few dependencies, no framework layers.
3. **Baselines before optimisation.** Exact dedup comes first; MinHash must earn its complexity.
4. **Every experiment is recorded.** Config, seed, git commit and metrics are saved for each run.
5. **Scope is frozen per release.** New ideas go to [future work](docs/FUTURE_WORK.md).

## Documentation

- [Project specification](docs/SPEC.md): question, hypothesis, data, metrics, definition of done
- [Roadmap](docs/ROADMAP.md): milestones and tasks
- [Background concepts](docs/LEARNING.md): MinHash, LSH, perplexity and experiment design, in plain terms
- [Design decisions](docs/decisions/): why each tool and approach was chosen

## License

[MIT](LICENSE)
