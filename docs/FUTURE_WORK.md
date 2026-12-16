# Future work

Ideas that are **not** part of v0.1. Writing them here keeps each release focused.

## Next, from the v0.1 results

See [REPORT.md](REPORT.md#where-this-goes-next) for the reasoning behind each item.

- Template-aware deduplication: remove repeated boilerplate passages inside pages rather than whole pages
- Longer training (several passes over the data), where repeated pages are seen many times
- Noisier sources, such as less-filtered Common Crawl text, where duplicates are more common
- Memorisation: exact-match continuation rate on prompts drawn from repeated training pages
- Precision and recall of MinHash against exact Jaccard on a labelled sample
- A larger sample and model, to reduce seed-to-seed variation

## Longer term

- Scale the pipeline to tens of GB with streaming / multiprocessing
- Suffix-array based exact substring dedup (as in Lee et al., 2022)
- Semantic dedup with embeddings (SemDeDup)
- LLM-based quality verifier for synthetic data
- Larger models / scaling-law style sweep over dataset size
