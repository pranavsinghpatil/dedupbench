# DedupBench

[![CI](https://github.com/pranavsinghpatil/dedupbench/actions/workflows/ci.yml/badge.svg)](https://github.com/pranavsinghpatil/dedupbench/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**A reproducible study of how training-data deduplication affects a small language model, on real web data.**

> **Research question.** On real, already-cleaned web data, does removing exact and
> near-duplicate pages make a small language model learn better at a fixed training budget?

Large pre-training corpora contain many copies and near-copies of the same text. Removing them
is standard practice, but it costs compute and it is easy to assume it helps without measuring
it. DedupBench measures it, end to end, on real web data ([FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb))
at a scale that runs on a laptop.

## Result

Same ~7M-parameter model, same 30M-token budget, three seeds per training set,
scored on the same held-out FineWeb text:

| Training set | Pages | Validation perplexity (mean ± std, 3 seeds) |
|---|---|---|
| raw | 58,000 | 104.92 ± 1.82 |
| exact duplicates removed | 58,000 | 104.92 ± 1.82 |
| near-duplicates removed (MinHash) | 57,963 | 105.63 ± 0.72 |

**Takeaway.** FineWeb is already deduplicated so thoroughly that exact matching found no
copies and MinHash removed only 37 pages (0.06%). At a budget below one pass over the data,
further page-level deduplication brings no measurable gain: the differences sit within
seed-to-seed variation. The full write-up, including why and what comes next, is in
**[docs/REPORT.md](docs/REPORT.md)**.

## How it works

```
FineWeb pages ──► normalise ──► exact hash ──────────────► exact duplicates   (baseline)
                     │
                     └──► 3-word shingles ──► MinHash (128 numbers per page)
                                                   │
                                                   ▼
                                     LSH buckets (only pages sharing a band)
                                                   │
                                                   ▼
                              verify with exact Jaccard ──► near-duplicates
```

| Module | Role |
|---|---|
| `data` | Samples FineWeb `sample-10BT` by random row groups across all files (seeded, bounded memory) |
| `exact` | Unicode NFKC + lowercase + whitespace normalisation, SHA-256 fingerprints, exact-duplicate counts |
| `similarity` | k-word shingles and exact Jaccard similarity (the ground truth) |
| `minhash` | 128-function MinHash signatures in NumPy; signature agreement estimates Jaccard |
| `lsh` | Banded LSH to find candidate pairs without comparing every pair; `find_near_duplicates()` verifies them |
| `variants` | Splits off validation, removes leaked pages, builds the `raw` / `exact` / `minhash` training sets |
| `tokenizer` | Byte-level BPE trained once on `raw`, shared by every variant |
| `model` | A ~7M-parameter GPT-style Transformer, written out in plain PyTorch |
| `train` | Fixed-token-budget training (AdamW, warmup + cosine) and validation perplexity |
| `experiment` | `prepare` → `train` → `summarise`, driven by a TOML config; every run saves a `RunRecord` |

```python
from dedupbench.data import sample_fineweb
from dedupbench.lsh import find_near_duplicates

docs = dict(enumerate(sample_fineweb(50_000)))
pairs = find_near_duplicates(docs, threshold=0.5)  # {(i, j): jaccard, ...}
```

## Duplicate detection on FineWeb

| Sample (shuffled FineWeb `sample-10BT`) | Method | Duplicates found |
|---|---|---|
| 10,000 pages, unshuffled (one crawl dump) | Exact hash | 0 |
| 100,000 pages | Exact hash | 2 pairs (0.002%) |
| 5,000 pages | MinHash + LSH, Jaccard ≥ 0.8 | 0 pairs |
| 50,000 pages | MinHash + LSH, Jaccard ≥ 0.5 | 71 pairs (8 ≥ 0.6, none ≥ 0.7) |

**What the near-duplicates actually are.** Reading the top pairs shows they are *not* copied
articles but different pages sharing **website templates**: paywall stubs, review pop-ups,
product pages with common boilerplate. Whole-document deduplication can only keep both pages
(the model re-reads the boilerplate) or drop one (losing its unique content).

**From detection to training.** Milestone 3 trains the same model on each data variant at the
same compute and compares held-out perplexity (see [Result](#result)). The next release asks
whether removing only the *shared template text*, while keeping each page's unique content,
does better than whole-document deduplication.

## Status

| Milestone | Scope | Status |
|---|---|---|
| 0. Setup | Repo, tooling, CI, spec | ✅ |
| 1. Data pipeline + exact dedup | Baseline | ✅ |
| 2. MinHash / LSH | Near-duplicate detection on FineWeb | ✅ |
| 3. Model training | GPT-style model trained on raw / exact / MinHash data, 3 seeds each, fixed token budget | ✅ |
| 4. Report | Results, analysis, reproduction ([REPORT.md](docs/REPORT.md)) | ✅ |
| 5. Template-aware dedup | Remove repeated spans, keep unique content (next release) | ⏳ |

Quality bar: 80 tests, 100% coverage, strict type checking, CI on Python 3.11 to 3.13.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) (a fast Python package manager).

```bash
git clone https://github.com/pranavsinghpatil/dedupbench.git
cd dedupbench
make setup   # creates .venv, installs deps, installs git hooks
make check   # lint + type-check + tests, the same checks CI runs
uv run dedupbench --help
```

## Run the training experiment (Milestone 3)

Each step is one command and can be re-run on its own. Settings live in
[`configs/m3.toml`](configs/m3.toml).

```bash
uv run dedupbench prepare   --config configs/m3.toml   # FineWeb → raw / exact / minhash + tokens
uv run dedupbench train     --config configs/m3.toml --all   # 3 variants × 3 seeds, skips finished runs
uv run dedupbench summarise --config configs/m3.toml   # mean ± std validation perplexity
```

The full experiment runs on a single free-tier Colab T4 GPU via
[`notebooks/m3_colab.ipynb`](notebooks/m3_colab.ipynb). `configs/smoke.toml` runs a reduced
version on CPU to verify the pipeline.

## Repository layout

```
src/dedupbench/     library code (one module per pipeline stage, added per milestone)
tests/              pytest suite, mirrors src/
configs/            experiment configs (one file per experiment, committed)
notebooks/          Colab notebook that runs an experiment on a free GPU
data/               downloaded + processed datasets (git-ignored, regenerable)
experiments/        run records and metrics (git-ignored; the M3 records behind the report are committed)
docs/               spec, future work, design decisions
```

## Engineering principles

These keep the project finishable and free of technical debt:

1. **One working vertical slice at a time.** Each milestone runs end to end before the next starts.
2. **Simple code.** Python, NumPy, PyTorch, few dependencies, no framework layers.
3. **Baselines before optimisation.** Exact dedup comes first; each new method must earn its complexity.
4. **Every experiment is recorded.** Config, seed, git commit and metrics are saved for each run.
5. **Scope is frozen per release.** New ideas go to [future work](docs/FUTURE_WORK.md).

## Documentation

- [Report](docs/REPORT.md): results, analysis, next steps and how to reproduce
- [Project specification](docs/SPEC.md): question, hypothesis, data, metrics, definition of done
- [Design decisions](docs/decisions/): why each tool and approach was chosen

## License

[MIT](LICENSE)
