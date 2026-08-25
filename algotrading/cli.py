"""CLI entry point: python -m algotrading run --capital 10000 [--tickers ...] [--advance-day]"""

import argparse
import logging

from .config import load_settings
from .pipeline import run_pipeline
from .report import print_summary, save_chart


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="algotrading", description="Algorithmic trading interface")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Screen, analyze, backtest, and forecast for a given capital amount")
    run_parser.add_argument("--capital", type=float, required=True, help="Amount of capital to allocate")
    run_parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers (defaults to the built-in universe)")
    run_parser.add_argument("--advance-day", action="store_true", help="Also advance the persisted paper-trade portfolio by one day")
    run_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    settings = load_settings()
    tickers = [t.strip().upper() for t in args.tickers.split(",")] if args.tickers else []

    if args.command == "run":
        if args.capital <= 0:
            parser.error("--capital must be positive")

        result = run_pipeline(settings, capital=args.capital, tickers=tickers, advance_paper_day=args.advance_day)
        print_summary(result, args.capital)
        chart_path = save_chart(result, settings["report_dir"])
        print(f"\nChart saved to: {chart_path}")


if __name__ == "__main__":
    main()
