"""Command-line entry point: ``dedupbench <command>``.

Milestone 3 commands, in the order you run them::

    dedupbench prepare   --config configs/m3.toml
    dedupbench train     --config configs/m3.toml --variant raw --seed 0
    dedupbench train     --config configs/m3.toml --all
    dedupbench summarise --config configs/m3.toml
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from dedupbench import __version__
from dedupbench.experiment import ExperimentConfig, prepare, run, summarise
from dedupbench.variants import VARIANTS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dedupbench",
        description="Measure how deduplication affects small language-model training.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command")

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--config", type=Path, required=True, help="experiment TOML file")
        return sub

    add("prepare", "download data, build raw/exact/minhash variants, tokenize")
    train = add("train", "train models and save run records")
    train.add_argument("--variant", choices=VARIANTS)
    train.add_argument("--seed", type=int)
    train.add_argument(
        "--all", action="store_true", help="every variant x every seed; skips finished runs"
    )
    train.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    add("summarise", "print the results table")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    # Show this package's progress messages; keep third-party libraries at warnings only.
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", force=True
    )
    logging.getLogger("dedupbench").setLevel(logging.INFO)
    config = ExperimentConfig.load(args.config)

    if args.command == "prepare":
        print(json.dumps(prepare(config), indent=2))
    elif args.command == "train":
        if args.all:
            jobs = [(v, s) for s in config.seeds for v in VARIANTS]
        elif args.variant is not None and args.seed is not None:
            jobs = [(args.variant, args.seed)]
        else:
            parser.error("train needs --all, or both --variant and --seed")
        for variant, seed in jobs:
            if args.all and (config.runs_dir / f"{config.name}-{variant}-seed{seed}.json").exists():
                print(f"{config.name}-{variant}-seed{seed}: already complete, skipping")
                continue
            record = run(config, variant, seed, device=args.device)
            print(f"{record.name}: val perplexity {record.metrics['val_perplexity']:.2f}")
    else:
        print(summarise(config.runs_dir))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
