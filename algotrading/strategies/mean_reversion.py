"""RSI mean-reversion: a contrarian counterpoint to the trend-following main
strategy. Buys when RSI is deeply oversold, sells on a bounce back to a
moderate/neutral level - no MACD, trend, or momentum factors at all.

Same stop-loss / per-position cap / max-drawdown circuit breaker
(algotrading.risk) as every other engine.
"""

import pandas as pd

from .. import risk
from ..backtest.metrics import Metrics, compute_metrics
from ..backtest.portfolio import Portfolio


def run_mean_reversion_backtest(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    lookback_days: int,
    rsi_buy: float,
    rsi_sell: float,
    stop_loss_pct: float = 0.10,
    max_position_pct: float = 0.30,
    max_drawdown_pct: float = 0.25,
) -> tuple[Metrics, list[float]]:
    aligned = {}
    for ticker, df in indicator_frames.items():
        clean = df.dropna(subset=["close", "rsi_14"])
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

    for date in common_index:
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}
        day_rsi = {ticker: float(df.loc[date, "rsi_14"]) for ticker, df in aligned.items()}

        for ticker in list(portfolio.positions):
            stopped_out = risk.stop_loss_triggered(portfolio.cost_basis.get(ticker), day_prices[ticker], stop_loss_pct)
            if day_rsi[ticker] >= rsi_sell or stopped_out:
                portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

        buy_candidates = [
            ticker for ticker in aligned if ticker not in portfolio.positions and day_rsi[ticker] <= rsi_buy
        ]
        if buy_candidates and portfolio.cash > 0 and not risk.drawdown_breached(portfolio, day_prices, max_drawdown_pct):
            cash_to_split = portfolio.cash
            current_equity = portfolio.market_value(day_prices)
            budget_each = cash_to_split / len(buy_candidates)
            for ticker in buy_candidates:
                budget = risk.capped_budget(budget_each, current_equity, max_position_pct)
                shares = int(budget // day_prices[ticker])
                if shares > 0:
                    portfolio.buy(ticker, shares, day_prices[ticker])

        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve
