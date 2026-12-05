# DedupBench specification (v0.1, draft)

This is the contract for the first release. If something is not in here, it is not in v0.1.
Items marked **[decide]** are settled in the first working session, before any pipeline code.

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

## 4. Data **[decide]**

Criteria: public, small enough to process on a laptop (≤ ~1 GB), contains real duplication.

| Candidate | Why | Concern |
|---|---|---|
| TinyStories | Designed for tiny LMs; synthetic, so likely many near-duplicates | Duplication may be unrealistically high |
| WikiText-103 | Standard LM benchmark, well understood | Already fairly clean; effect may be small |
| A slice of C4 / FineWeb | Real web text, realistic duplication | Needs care to keep size small |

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
