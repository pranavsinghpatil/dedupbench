# DedupBench specification (v0.1)

This is the contract for the first release. If something is not in here, it is not in v0.1.
The results are in [REPORT.md](REPORT.md).

## 1. Research question

How does MinHash-based near-duplicate removal affect the quality of a small language model
trained on a fixed compute budget?

## 2. Hypothesis

- **H1.** Training on near-deduplicated data gives lower validation perplexity than training on
  the raw data, at the same number of training tokens.
- **H2.** Near-deduplication reduces verbatim memorisation of repeated training examples.
- **Null result we accept:** no measurable difference beyond seed-to-seed noise. That still gets
  reported, with the evidence.

## 3. Conditions compared

| Variant | What it is |
|---|---|
| `raw` | The corpus as downloaded (after normalisation) |
| `exact` | Exact duplicates removed (baseline) |
| `minhash@t` | Exact duplicates removed, then near-duplicates at Jaccard threshold `t` (one page kept per group) |

Milestone 3 uses `t = 0.5`, because Milestone 2 found no pairs at 0.7 or above on this data
(see §4). Higher thresholds would make `minhash` identical to `exact`.

Everything else is held constant: model architecture, tokenizer, number of training tokens,
optimiser settings, seeds, and the validation set.

## 4. Data

**FineWeb `sample-10BT`** ([HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)),
sampled with a fixed seed so every sample spans many Common Crawl dumps.

**Sampling.** Milestones 1 and 2 streamed the subset through `datasets` with a 10,000-document
shuffle buffer (seed 42). At 60,000 documents that stream exceeded the memory of a Colab runtime,
so from Milestone 3 the sampler reads Parquet row groups directly: row groups are drawn at random
from all files, only the `text` column is read, and at most 500 documents are kept per row group.
Memory is bounded by one row group. The Milestone 1 and 2 figures below come from the earlier
streaming sample.

Why FineWeb: it is real web pre-training data. FineWeb deduplicated *within* each crawl dump
but not *across* dumps, so realistic cross-dump and near-duplicates remain. Smaller, cleaner
alternatives (TinyStories, WikiText-103) were considered and rejected as less representative.

**Milestone 1 finding:** exact dedup finds almost nothing: 0 duplicates in the first 10k
unshuffled documents (a single dump) and 2 in 100k shuffled documents (0.002%). Any effect of
deduplication on this data must therefore come from near-duplicates, which is what MinHash tests.

**Milestone 2 finding:** MinHash + LSH (3-word shingles, 128 permutations, 32 bands) on 50,000 shuffled pages
found 71 pairs with Jaccard ≥ 0.5, 8 ≥ 0.6, none ≥ 0.7. Manual inspection shows they are distinct
pages sharing website templates (paywall stubs, review pop-ups, product boilerplate), not copied
articles. Whole-document dedup at a typical 0.8 threshold therefore removes nothing here, which
motivates span-level (template-aware) deduplication as the next condition to test.

**Leakage rule:** the validation set is split off *first*. Any training page that is an exact or
near copy of a validation page is removed from *every* variant, so no validation document (or
near-copy of one) appears in training, and all variants are scored on the same validation set.

## 5. Methods

- **Normalisation:** lowercase, Unicode NFKC, collapse whitespace. Fixed before any dedup runs.
- **Exact dedup:** hash of normalised text; keep the first occurrence.
- **MinHash + LSH:** word or character n-gram shingles, `num_perm` hash functions, banding into
  `b` bands of `r` rows. Candidate pairs are verified with true Jaccard similarity.
- **Tokenizer:** byte-level BPE (8,192 tokens) trained once on the `raw` training text and shared
  by every variant.
- **Model:** small decoder-only Transformer (~7M parameters: 6 layers, width 256, context 256),
  trained from scratch.
- **Training:** every run sees the same number of training tokens (30M), sampled as random
  windows; AdamW with warmup and cosine decay. Seeds fix the starting weights and batch order.

## 6. Metrics

| Area | Metric |
|---|---|
| Dedup quality | Precision / recall of MinHash against exact Jaccard on a labelled sample |
| Dedup cost | Wall-clock time, peak memory, % of documents and tokens removed |
| Model quality | Validation loss and perplexity (mean ± std over ≥ 3 seeds) |
| Memorisation | Exact-match continuation rate on prompts drawn from repeated training docs |

v0.1 reports model quality and dedup counts. Dedup precision/recall and memorisation (H2) are
scheduled for the next release; see [FUTURE_WORK.md](FUTURE_WORK.md).

## 7. Definition of done (v0.1)

- [x] `make check` passes on CI.
- [x] One command reproduces each dataset variant from scratch.
- [x] One command trains and evaluates a model on a given variant from a config file.
- [x] Every number in the report links to a committed config and a run record.
- [x] Report covers results, limitations, and negative results.

## 8. Out of scope for v0.1

Terabyte-scale processing, distributed/Spark pipelines, synthetic-data or LLM verifiers,
web UI, models larger than fits comfortably on a laptop or a free GPU. See
[FUTURE_WORK.md](FUTURE_WORK.md).
