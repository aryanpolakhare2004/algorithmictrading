"""CLI entry point:
  python -m algotrading run --capital 10000 [--tickers ...] [--advance-day]
  python -m algotrading train [--tickers ...]
  python -m algotrading compare-strategies --capital 10000 [--tickers ...] [--strategies rule_ml,sma,...]
"""

import argparse
import logging

from .config import load_settings
from .pipeline import STRATEGY_NAMES, run_pipeline, run_strategy_comparison, train_ml_model
from .report import print_strategy_comparison, print_summary, save_chart, save_strategy_comparison_chart


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="algotrading", description="Algorithmic trading interface")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Screen, analyze, backtest, and forecast for a given capital amount")
    run_parser.add_argument("--capital", type=float, required=True, help="Amount of capital to allocate")
    run_parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers (defaults to the built-in universe)")
    run_parser.add_argument("--advance-day", action="store_true", help="Also advance the persisted paper-trade portfolio by one day")
    run_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    train_parser = subparsers.add_parser("train", help="Train the ML signal-confirmation classifier")
    train_parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers (defaults to the built-in universe)")
    train_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    compare_parser = subparsers.add_parser(
        "compare-strategies", help="Backtest and compare multiple strategies (rule+ML, SMA crossover, buy & hold, momentum, mean-reversion) side by side"
    )
    compare_parser.add_argument("--capital", type=float, required=True, help="Amount of capital to allocate")
    compare_parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers (defaults to the built-in universe)")
    compare_parser.add_argument(
        "--strategies", type=str, default=None,
        help=f"Comma-separated strategy names to compare (default: all of {','.join(STRATEGY_NAMES)})",
    )
    compare_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")

    return parser


def _print_training_report(report) -> None:
    print("\n=== ML Signal Model Training (walk-forward validation) ===")
    print(f"{'Fold':<6}{'Train Acc':>11}{'Test Acc':>10}{'Baseline':>10}{'Balanced':>10}{'Gap':>9}")
    for i, r in enumerate(report.fold_reports, start=1):
        print(
            f"{i:<6}{r.train_accuracy:>11.2%}{r.test_accuracy:>10.2%}{r.baseline_accuracy:>10.2%}"
            f"{r.balanced_accuracy:>10.2%}{r.train_test_gap:>+9.2%}"
        )

    print(f"\nMean test accuracy:     {report.mean_test_accuracy:.2%} (std {report.std_test_accuracy:.2%} across {len(report.fold_reports)} folds)")
    print(f"Mean majority baseline: {report.mean_baseline_accuracy:.2%}")
    print(f"Mean balanced accuracy: {report.mean_balanced_accuracy:.2%}")
    print(f"Mean train-test gap:    {report.mean_train_test_gap:+.2%}")

    if report.mean_test_accuracy < report.mean_baseline_accuracy:
        print("\nWarning: mean test accuracy across folds is below the majority-class baseline - this model is not adding signal yet.")
    if report.mean_train_test_gap > 0.15:
        print("\nWarning: large average train-test gap suggests overfitting - consider a smaller/simpler model or more data.")
    if report.std_test_accuracy > 0.05:
        print("\nNote: test accuracy varies notably across time windows - performance isn't consistent across periods.")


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

    elif args.command == "train":
        report = train_ml_model(settings, tickers)
        _print_training_report(report)
        print(f"\nModel saved to: {settings['ml_model_path']}")

    elif args.command == "compare-strategies":
        if args.capital <= 0:
            parser.error("--capital must be positive")

        strategy_names = None
        if args.strategies:
            strategy_names = [s.strip() for s in args.strategies.split(",") if s.strip()]
            unknown = set(strategy_names) - set(STRATEGY_NAMES)
            if unknown:
                parser.error(f"Unknown strategy name(s): {', '.join(sorted(unknown))} (choose from {', '.join(STRATEGY_NAMES)})")

        comparison = run_strategy_comparison(settings, capital=args.capital, tickers=tickers, strategy_names=strategy_names)
        print_strategy_comparison(comparison)
        chart_path = save_strategy_comparison_chart(comparison, settings["report_dir"])
        print(f"\nChart saved to: {chart_path}")


if __name__ == "__main__":
    main()
