"""Console summary table + an equity-curve/allocation chart image for a pipeline run."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .pipeline import PipelineResult, SmaComparisonResult


def print_summary(result: PipelineResult, capital: float) -> None:
    signal_by_ticker = {s.ticker: s for s in result.signals}

    print(f"\n=== Candidates & Signals (capital: ${capital:,.2f}) ===")
    if not result.ml_model_loaded:
        print("(No trained ML model - signal is rule-based only. Run `python -m algotrading train` to enable ML confirmation.)")
    print(f"{'Ticker':<8}{'Price':>10}{'Signal':>8}{'Rule':>7}{'ML':>6}{'Score':>7}{'RSI14':>8}{'Mom63d':>9}")
    for c in result.candidates:
        s = signal_by_ticker[c.ticker]
        ml_label = s.ml_direction or "-"
        print(
            f"{c.ticker:<8}{c.last_close:>10.2f}{s.signal:>8}{s.rule_signal:>7}{ml_label:>6}{s.score:>7.1f}"
            f"{c.rsi_14:>8.1f}{c.momentum_63d:>9.1%}"
        )

    print("\n=== Allocation (mean-variance optimized) ===")
    if not result.allocation.positions:
        print("No buy signals - capital held in cash.")
    else:
        for p in result.allocation.positions:
            weight = p.cost / result.allocation.capital
            print(f"{p.ticker:<8}{p.shares:>6} shares @ ${p.price:>8.2f} = ${p.cost:>10.2f}  ({weight:>5.1%})")
    print(f"Cash remaining: ${result.allocation.cash_remaining:,.2f}")

    m = result.backtest_metrics
    print("\n=== Backtest (historical simulation) ===")
    print(f"Total return: {m.total_return:.2%}")
    print(f"CAGR:         {m.cagr:.2%}")
    print(f"Sharpe:       {m.sharpe:.2f}")
    print(f"Max drawdown: {m.max_drawdown:.2%}")
    print(f"Win rate:     {m.win_rate:.2%}")

    print("\n=== Forecasts ===")
    for ticker, f in result.forecasts.items():
        print(f"{ticker:<8} last=${f.last_close:>8.2f}  expected {len(f.forecast_prices)}d return: {f.expected_return:+.2%}")

    if result.paper_portfolio is not None:
        pp = result.paper_portfolio
        print("\n=== Paper Trading (forward simulation) ===")
        print(f"Cash: ${pp.cash:,.2f}")
        print(f"Positions: {pp.positions}")
        if pp.equity_curve:
            print(f"Latest equity: ${pp.equity_curve[-1]:,.2f} (over {len(pp.equity_curve)} recorded day(s))")


def save_chart(result: PipelineResult, report_dir: str, filename: str = "run_summary.png") -> str:
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(report_dir) / filename)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(result.backtest_equity_curve)
    axes[0].set_title("Backtest Equity Curve")
    axes[0].set_xlabel("Trading day")
    axes[0].set_ylabel("Equity ($)")

    if result.allocation.positions:
        labels = [p.ticker for p in result.allocation.positions] + ["Cash"]
        sizes = [p.cost for p in result.allocation.positions] + [result.allocation.cash_remaining]
        axes[1].pie(sizes, labels=labels, autopct="%1.0f%%")
        axes[1].set_title("Allocation")
    else:
        axes[1].text(0.5, 0.5, "No positions", ha="center", va="center")
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def print_sma_comparison(result: SmaComparisonResult) -> None:
    print("\n=== Strategy Comparison: SMA Crossover vs Rule+ML Strategy ===")
    print(f"{'Metric':<16}{'SMA Crossover':>16}{'Rule+ML Strategy':>19}")

    def row(label: str, sma_value: float, strategy_value: float, as_pct: bool) -> None:
        if as_pct:
            print(f"{label:<16}{sma_value:>16.2%}{strategy_value:>19.2%}")
        else:
            print(f"{label:<16}{sma_value:>16.2f}{strategy_value:>19.2f}")

    sma, strat = result.sma_metrics, result.strategy_metrics
    row("Total return", sma.total_return, strat.total_return, True)
    row("CAGR", sma.cagr, strat.cagr, True)
    row("Sharpe", sma.sharpe, strat.sharpe, False)
    row("Max drawdown", sma.max_drawdown, strat.max_drawdown, True)
    row("Win rate", sma.win_rate, strat.win_rate, True)

    if sma.total_return > strat.total_return:
        print("\nSMA crossover outperformed the rule+ML strategy over this backtest window.")
    else:
        print("\nThe rule+ML strategy outperformed SMA crossover over this backtest window.")


def save_sma_comparison_chart(result: SmaComparisonResult, report_dir: str, filename: str = "sma_comparison.png") -> str:
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    out_path = str(Path(report_dir) / filename)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result.sma_equity_curve, label="SMA Crossover")
    ax.plot(result.strategy_equity_curve, label="Rule+ML Strategy")
    ax.set_title("Equity Curve Comparison")
    ax.set_xlabel("Trading day (index - the two backtests may span slightly different date ranges)")
    ax.set_ylabel("Equity ($)")
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
