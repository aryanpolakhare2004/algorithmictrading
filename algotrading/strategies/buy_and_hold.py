"""Buy-and-hold baseline: equal-weight buy across every ticker in the universe
on day one, then hold to the end - no signals, no rebalancing, no trading at
all. The simplest possible comparison point for "is any of this machinery
actually adding value?"

Deliberately has none of the risk controls (algotrading.risk) applied
elsewhere - the whole point of this baseline is to show what happens with no
active management whatsoever, stop-loss included.
"""

import pandas as pd

from ..backtest.metrics import Metrics, compute_metrics
from ..backtest.portfolio import Portfolio


def run_buy_and_hold_backtest(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    lookback_days: int,
) -> tuple[Metrics, list[float]]:
    aligned = {}
    for ticker, df in indicator_frames.items():
        clean = df.dropna(subset=["close"])
        if clean.empty:
            continue
        aligned[ticker] = clean.tail(lookback_days)

    if not aligned:
        return compute_metrics([capital]), [capital]

    common_index = None
    for df in aligned.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)
    aligned = {ticker: df.loc[common_index] for ticker, df in aligned.items()}

    portfolio = Portfolio(cash=capital)
    tickers = list(aligned)
    budget = capital / len(tickers)

    first_date = common_index[0]
    for ticker in tickers:
        price = float(aligned[ticker].loc[first_date, "close"])
        shares = int(budget // price)
        if shares > 0:
            portfolio.buy(ticker, shares, price)

    for date in common_index:
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}
        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve
