"""Command-line entry point: ``dedupbench <command>``.

Commands are added here as each milestone lands (e.g. ``dedupbench exact``
in Milestone 1, ``dedupbench minhash`` in Milestone 2).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from dedupbench import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dedupbench",
        description="Measure how deduplication affects small language-model training.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
