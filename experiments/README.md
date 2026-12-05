# experiments/

Each run writes a `RunRecord` JSON here (config, seed, git commit, metrics).
Records are git-ignored because they are regenerable; results that make it into
the report are summarised in `docs/` with a pointer to the config that produced them.
