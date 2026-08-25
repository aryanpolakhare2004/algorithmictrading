"""Event-driven day-by-day backtest of the rule-based signal strategy.

Walks the trailing `lookback_days` of each candidate's indicator history in
lockstep. Each day: existing positions with a "sell" signal are liquidated,
and available cash is split evenly across tickers currently signaling "buy"
that aren't already held. Equity (cash + mark-to-market positions) is recorded
daily to build the equity curve used for metrics.
"""

import pandas as pd

from ..analysis.screener import Candidate
from .metrics import Metrics, compute_metrics
from .portfolio import Portfolio


def run_backtest(
    candidates: list[Candidate],
    capital: float,
    lookback_days: int,
    rsi_oversold: float,
    rsi_overbought: float,
) -> tuple[Metrics, list[float]]:
    aligned = _align_indicator_frames(candidates, lookback_days)
    if not aligned:
        return compute_metrics([capital]), [capital]

    portfolio = Portfolio(cash=capital)
    dates = next(iter(aligned.values())).index

    for date in dates:
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}

        for ticker in list(portfolio.positions):
            if ticker not in aligned:
                continue
            signal = _signal_on_day(aligned[ticker], date, rsi_oversold, rsi_overbought)
            if signal == "sell":
                portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

        buy_candidates = [
            ticker
            for ticker, df in aligned.items()
            if ticker not in portfolio.positions
            and _signal_on_day(df, date, rsi_oversold, rsi_overbought) == "buy"
        ]
        if buy_candidates and portfolio.cash > 0:
            budget = portfolio.cash / len(buy_candidates)
            for ticker in buy_candidates:
                shares = int(budget // day_prices[ticker])
                if shares > 0:
                    portfolio.buy(ticker, shares, day_prices[ticker])

        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve


def _align_indicator_frames(candidates: list[Candidate], lookback_days: int) -> dict[str, pd.DataFrame]:
    aligned = {}
    for c in candidates:
        df = c.indicators.dropna(subset=["sma_50", "rsi_14", "macd_diff"])
        if df.empty:
            continue
        aligned[c.ticker] = df.tail(lookback_days)

    if not aligned:
        return {}

    common_index = None
    for df in aligned.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)

    return {ticker: df.loc[common_index] for ticker, df in aligned.items()}


def _signal_on_day(df: pd.DataFrame, date, rsi_oversold: float, rsi_overbought: float) -> str:
    row = df.loc[date]
    score = 0.0

    if row["rsi_14"] <= rsi_oversold:
        score += 1
    elif row["rsi_14"] >= rsi_overbought:
        score -= 1

    score += 1 if row["macd_diff"] > 0 else -1
    score += 1 if row["close"] > row["sma_50"] else -1

    if score >= 2:
        return "buy"
    if score <= -2:
        return "sell"
    return "hold"
