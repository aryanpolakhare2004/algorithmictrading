"""Classic SMA crossover ("golden cross" / "death cross") strategy.

A simple, well-known alternative to the rule+ML strategy in
backtest/engine.py - buys on a golden cross (fast SMA crosses above slow
SMA), sells on a death cross (fast crosses below slow), trading every ticker
in the given universe directly (no screener/liquidity filtering). Reuses the
same Portfolio bookkeeping and metrics as the rest of the backtest package,
so its results are directly comparable to the main strategy's.
"""

import pandas as pd

from ..backtest.metrics import Metrics, compute_metrics
from ..backtest.portfolio import Portfolio


def _crossover_signals(df: pd.DataFrame, fast_col: str, slow_col: str) -> pd.DataFrame:
    diff = df[fast_col] - df[slow_col]
    cross_up = (diff > 0) & (diff.shift(1) <= 0)
    cross_down = (diff < 0) & (diff.shift(1) >= 0)
    return pd.DataFrame({"cross_up": cross_up, "cross_down": cross_down}, index=df.index)


def run_sma_crossover_backtest(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    lookback_days: int,
    fast_col: str = "sma_20",
    slow_col: str = "sma_50",
) -> tuple[Metrics, list[float]]:
    aligned = {}
    signals = {}
    for ticker, df in indicator_frames.items():
        clean = df.dropna(subset=[fast_col, slow_col])
        if clean.empty:
            continue
        aligned[ticker] = clean.tail(lookback_days)

    if not aligned:
        return compute_metrics([capital]), [capital]

    common_index = None
    for df in aligned.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)
    aligned = {ticker: df.loc[common_index] for ticker, df in aligned.items()}
    signals = {ticker: _crossover_signals(df, fast_col, slow_col) for ticker, df in aligned.items()}

    portfolio = Portfolio(cash=capital)

    for date in common_index:
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}

        for ticker in list(portfolio.positions):
            if ticker in signals and bool(signals[ticker].loc[date, "cross_down"]):
                portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

        buy_candidates = [
            ticker
            for ticker in aligned
            if ticker not in portfolio.positions and bool(signals[ticker].loc[date, "cross_up"])
        ]
        if buy_candidates and portfolio.cash > 0:
            cash_to_split = portfolio.cash  # fixed snapshot - portfolio.buy() below mutates portfolio.cash
            budget = cash_to_split / len(buy_candidates)
            for ticker in buy_candidates:
                shares = int(budget // day_prices[ticker])
                if shares > 0:
                    portfolio.buy(ticker, shares, day_prices[ticker])

        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve
