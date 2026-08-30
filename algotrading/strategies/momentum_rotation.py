"""Momentum rotation: every rebalance_days, ranks the universe by the existing
momentum_63d indicator (already computed - no new indicator needed) and
equal-weight buys the top_n, selling anything that fell out of the top ranks.
Holds between rebalances. Tests pure trend-following without RSI/MACD/ML.

Stop-loss and the max-drawdown circuit breaker (algotrading.risk) are checked
every day regardless of the rebalance schedule, same as every other engine;
the per-position budget cap only applies at rebalance time, when positions
are actually sized.
"""

import pandas as pd

from .. import risk
from ..backtest.metrics import Metrics, compute_metrics
from ..backtest.portfolio import Portfolio


def run_momentum_rotation_backtest(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    lookback_days: int,
    top_n: int,
    rebalance_days: int,
    stop_loss_pct: float = 0.10,
    max_position_pct: float = 0.30,
    max_drawdown_pct: float = 0.25,
) -> tuple[Metrics, list[float]]:
    aligned = {}
    for ticker, df in indicator_frames.items():
        clean = df.dropna(subset=["close", "momentum_63d"])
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

    for i, date in enumerate(common_index):
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}

        for ticker in list(portfolio.positions):
            if ticker not in aligned:
                continue
            if risk.stop_loss_triggered(portfolio.cost_basis.get(ticker), day_prices[ticker], stop_loss_pct):
                portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

        if i % rebalance_days == 0:
            ranked = sorted(aligned, key=lambda t: aligned[t].loc[date, "momentum_63d"], reverse=True)
            top = set(ranked[:top_n])

            for ticker in list(portfolio.positions):
                if ticker not in top:
                    portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

            new_buys = [ticker for ticker in top if ticker not in portfolio.positions]
            if new_buys and portfolio.cash > 0 and not risk.drawdown_breached(portfolio, day_prices, max_drawdown_pct):
                cash_to_split = portfolio.cash
                current_equity = portfolio.market_value(day_prices)
                budget_each = cash_to_split / len(new_buys)
                for ticker in new_buys:
                    budget = risk.capped_budget(budget_each, current_equity, max_position_pct)
                    shares = int(budget // day_prices[ticker])
                    if shares > 0:
                        portfolio.buy(ticker, shares, day_prices[ticker])

        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve
