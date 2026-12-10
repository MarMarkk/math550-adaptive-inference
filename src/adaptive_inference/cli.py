"""Command line entry point: ``adaptive-inference``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .config import MODES, Config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adaptive-inference",
        description="Adaptive inference for math word problems: learn when resampling or "
                    "self-feedback is worth its token cost.",
    )
    parser.add_argument("--mode", choices=MODES, default="pilot",
                        help="synthetic: fabricated responses, no GPU (smoke test); pilot: small "
                             "real run; full: full study incl. P1 transfer (default: pilot)")
    parser.add_argument("--replay", action="store_true",
                        help="only re-analyse cached generations in --results-dir; no GPU needed")
    parser.add_argument("--results-dir", type=Path, default=Path("results"),
                        help="root folder; outputs go to <results-dir>/<mode> (default: results)")
    parser.add_argument("--model", default=Config.model)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--max-new-tokens", type=int, default=Config.max_new_tokens)
    parser.add_argument("--no-p1", action="store_true", help="skip the GSM-Symbolic P1 extension")
    parser.add_argument("--quiet", action="store_true", help="do not print result tables")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = Config(mode=args.mode, seed=args.seed, model=args.model, batch_size=args.batch_size,
                 max_new_tokens=args.max_new_tokens, results_dir=args.results_dir,
                 replay=args.replay, p1=not args.no_p1)
    from .pipeline import run

    run(cfg, verbose=not args.quiet)


if __name__ == "__main__":
    main()
