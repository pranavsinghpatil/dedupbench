# DedupBench specification (v0.1, draft)

This is the contract for the first release. If something is not in here, it is not in v0.1.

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
| `minhash@t` | Near-duplicates removed at Jaccard threshold `t` (e.g. 0.7, 0.8, 0.9) |

Everything else is held constant: model architecture, tokenizer, number of training tokens,
optimiser settings, seeds, and the validation set.

## 4. Data

**FineWeb `sample-10BT`** ([HuggingFaceFW/fineweb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)),
streamed and shuffled with a fixed seed so every sample spans many Common Crawl dumps.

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

**Leakage rule:** the validation and test sets are split off *first* and deduplicated *against*
the training set, so no validation document (or near-copy of one) appears in training.

## 5. Methods

- **Normalisation:** lowercase, Unicode NFKC, collapse whitespace. Fixed before any dedup runs.
- **Exact dedup:** hash of normalised text; keep the first occurrence.
- **MinHash + LSH:** word or character n-gram shingles, `num_perm` hash functions, banding into
  `b` bands of `r` rows. Candidate pairs are verified with true Jaccard similarity.
- **Model:** small decoder-only Transformer (target ~1 to 10M parameters), trained from scratch.

## 6. Metrics

| Area | Metric |
|---|---|
| Dedup quality | Precision / recall of MinHash against exact Jaccard on a labelled sample |
| Dedup cost | Wall-clock time, peak memory, % of documents and tokens removed |
| Model quality | Validation loss and perplexity (mean ± std over ≥ 3 seeds) |
| Memorisation | Exact-match continuation rate on prompts drawn from repeated training docs |

## 7. Definition of done (v0.1)

- [ ] `make check` passes on CI.
- [ ] One command reproduces each dataset variant from scratch.
- [ ] One command trains and evaluates a model on a given variant from a config file.
- [ ] Every number in the report links to a committed config and a run record.
- [ ] Report covers results, limitations, and negative results.

## 8. Out of scope for v0.1

Terabyte-scale processing, distributed/Spark pipelines, synthetic-data or LLM verifiers,
web UI, models larger than fits comfortably on a laptop or a free GPU. See
[FUTURE_WORK.md](FUTURE_WORK.md).
