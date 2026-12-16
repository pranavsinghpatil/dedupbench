# DedupBench v0.1 report: does deduplication help a small language model?

## Summary
I trained a 6.9M-parameter GPT-style model on three versions of the same 58,000 FineWeb pages: unchanged, with exact duplicates removed, and with near-duplicates removed using MinHash. Each version got the same model, the same training budget (30M tokens) and three random seeds. All three reached the same held-out perplexity within seed-to-seed variation (about 105). The reason is the data itself. FineWeb is already heavily deduplicated, so exact matching found no copies and MinHash removed only 37 pages (0.06%). On a source this clean, extra page-level deduplication has no measurable effect at this scale, which points the next experiments toward longer training and noisier sources.

## Why I Built This
Almost every modern language model is trained on text scraped from the web, and the web repeats itself: mirrored articles, copied boilerplate, templated product pages. Removing those repeats (deduplication) is treated as a standard step, but I wanted to see its effect for myself rather than take it on trust. So I built DedupBench to answer one question: on real web data, does removing duplicate pages actually help a small model learn better? I trained the same model on three versions of the same corpus (unchanged, exact copies removed, and near-copies removed with MinHash), gave each the same training budget, and measured how well each one predicts text it has never seen.

## The Setup
*Data.* I sampled 60,000 pages from FineWeb (sample-10BT) by reading random Parquet row groups with a fixed seed. The first 2,000 pages became the evaluation set, and the training pool never sees them. Any training page that matched an evaluation page, exactly or approximately, would have been removed. None did.

*Three training sets.*
- **raw:** all 58,000 remaining pages.
- **exact:** pages with identical normalised text removed (lowercase, Unicode-normalised, whitespace collapsed, then compared by SHA-256 hash). 0 found, so 58,000 pages.
- **minhash:** near-duplicates removed, meaning page pairs that share at least half their 3-word phrases (Jaccard ≥ 0.5). Found with 128-function MinHash and 32-band LSH, keeping one page per group. 92 pairs, 37 pages removed, 57,963 left.

*Tokenizer.* Byte-level BPE with an 8,192-token vocabulary, trained once on the raw set and shared by all three.

*Model.* A decoder-only Transformer in the GPT-2 style: 6 layers, 8 attention heads, width 256, context 256 tokens, input and output embeddings tied. 6,901,760 parameters.

*Training.* 30M tokens per run (1,831 steps of 64 × 256 tokens), AdamW with a learning rate of 1e-3 after 100 warm-up steps, cosine decay to 1e-4, weight decay 0.1, and mixed precision on a single Colab T4 GPU. Each set was trained with seeds 0, 1 and 2, for 9 runs in total.

## Keeping the Comparison Fair
The only thing that changes between the three training sets is the pages they contain. Everything else is held fixed:
- **Same model and starting point.** Every run uses the same architecture. A given seed produces the same initial weights and the same order of training batches whichever set it trains on.
- **Same training budget.** Every run reads exactly 30M tokens, whatever the size of its set. A smaller set is not given less training, and none is trained for longer.
- **Same tokenizer.** All three sets are encoded with one shared vocabulary, so their losses are measured in the same units.
- **Same exam.** Every model is scored on the same 1M tokens of held-out text, cut into the same fixed windows, and checked to share no pages with any training set.
- **Repeated runs.** Each set is trained with three seeds, so the variation caused by chance alone can be measured and compared with any difference between sets.
- **Full records.** Every run saves its configuration, metrics and the exact code commit, so each number in this report can be traced back to how it was produced.

One built-in check confirms the pipeline is deterministic. Because exact matching removed no pages, the raw and exact sets are identical, and their runs produced identical results to every decimal place.

## What the Numbers Say

| Training set | Pages | Unique training tokens | Passes over the data | Validation perplexity (mean ± std, 3 seeds) |
|---|---|---|---|---|
| raw | 58,000 | 48,052,208 | 0.62 | 104.92 ± 1.82 |
| exact | 58,000 | 48,052,208 | 0.62 | 104.92 ± 1.82 |
| minhash | 57,963 | 48,042,033 | 0.62 | 105.63 ± 0.72 |

Perplexity measures how uncertain a model is when predicting the next token. Lower is better, and a perplexity of 105 means the model is, on average, about as unsure as if it were choosing between 105 equally likely tokens.

The three sets finish within one point of each other. The gap between minhash and raw (0.71) is smaller than the variation between seeds on the raw set alone (1.82), so it cannot be told apart from chance. Removing exact and near-duplicate pages made no measurable difference to how well the model predicts unseen text. Each run took about 3 minutes on a T4, and preparing the data took 11 minutes.

## Why FineWeb Barely Moved
Two things explain the result, and both are visible in the table.

**The data was already clean.** FineWeb's own pipeline removes near-duplicates with MinHash within each Common Crawl snapshot before release. In my 60,000-page sample, exact matching found no copies at all, and MinHash found only 92 near-duplicate pairs, removing 37 pages (0.06% of the data). When I inspected the closest pairs in an earlier milestone, they were almost all templated pages: paywall notices, product listings and review pop-ups that share layout text but differ in content. Removing 37 pages out of 58,000 changes the training data too little to change the model.

**No page was seen twice.** Each model read 30M tokens from a set of about 48M, so it covered 62% of its data once and repeated nothing. Duplicates matter most when a model sees the same text many times, which is when it starts to memorise instead of generalise. At less than one pass, a duplicate behaves like any other page.

Together these give a clear, practical finding: on an already-deduplicated source like FineWeb, at a training budget below one pass over the data, further page-level deduplication brings no measurable gain. The effort is better spent elsewhere, and the next section describes where.

## Where This Goes Next
This study answers its question for one setting. Each of the following extends it to a setting where deduplication is expected to matter more:

- **Longer training.** Train for several passes over the data, where repeated pages are seen many times and their effect should become measurable.
- **Noisier sources.** Repeat the comparison on less-filtered web text, such as raw Common Crawl, where duplicates are far more common.
- **Memorisation.** Measure how often each model reproduces training text word for word. This was part of the original plan and is the effect most often linked to duplicates.
- **Template-aware deduplication.** The near-duplicates found here were mostly shared page templates. Removing repeated boilerplate passages inside pages, rather than whole pages, targets that redundancy directly without discarding the unique content around it.
- **Scale.** A larger sample and a larger model would tighten the seed-to-seed variation and make smaller effects detectable.

## Run It Yourself
Everything in this report comes from one configuration file, [`configs/m3.toml`](../configs/m3.toml), run at commit `342ec30`.

```bash
uv run dedupbench prepare   --config configs/m3.toml         # sample FineWeb, build raw / exact / minhash, tokenize
uv run dedupbench train     --config configs/m3.toml --all   # 3 training sets × 3 seeds
uv run dedupbench summarise --config configs/m3.toml         # the results table above
```

The notebook [`notebooks/m3_colab.ipynb`](../notebooks/m3_colab.ipynb) runs the same three steps on a free Colab T4 GPU. Each training run writes a JSON record with its configuration, metrics and code commit. The nine records behind this report are committed in [`experiments/m3/`](../experiments/m3/), so every number above can be checked against them.
