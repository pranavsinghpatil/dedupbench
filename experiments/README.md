# experiments/

Each training run writes a `RunRecord` JSON here (config, seed, git commit, metrics),
e.g. `experiments/m3/m3-minhash-seed0.json`. `dedupbench summarise --config <file>` turns
them into a results table.

Records are git-ignored because they are regenerable; results that make it into
the report are summarised in `docs/` with a pointer to the config that produced them.
