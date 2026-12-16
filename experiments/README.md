# experiments/

Each training run writes a `RunRecord` JSON here (config, seed, git commit, metrics),
e.g. `experiments/m3/m3-minhash-seed0.json`. `dedupbench summarise --config <file>` turns
them into a results table.

Records are git-ignored because they are regenerable, with one exception: the nine records
behind [docs/REPORT.md](../docs/REPORT.md) are committed in `m3/` so every reported number can
be checked against the run that produced it.
