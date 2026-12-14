# data/

Datasets live here but are **never committed** (see `.gitignore`).
Everything in this folder is regenerable from a command in the repository:

```
uv run dedupbench prepare --config configs/m3.toml
```

writes

```
data/m3/text/           validation + raw / exact / minhash pages as JSONL, and stats.json
data/m3/tokenizer.json  BPE tokenizer trained on raw
data/m3/*.npy           token ids (uint16) for validation and each variant
```
