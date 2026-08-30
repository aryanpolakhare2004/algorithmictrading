"""Event-driven day-by-day backtest of the rule-based signal strategy.

Unlike a naive backtest that only ever trades the stocks the screener likes
*today*, this walks the trailing `lookback_days` across the whole universe
and re-runs the screener's filter+rank logic on every single day
(`rank_eligible_tickers`), so the "buy" pool changes over time exactly as it
would have looked at each point in history. Each day: existing positions with
a "sell" signal are liquidated, and available cash is split evenly across
tickers that are both currently eligible (screened) and signaling "buy" and
aren't already held. Equity (cash + mark-to-market positions) is recorded
daily to build the equity curve used for metrics.

Buy/sell signals use the exact same scoring formula as the live "today"
signal (models.signals.score_row), so backtested trades aren't a
re-implementation of that rule - they're driven by it directly. When
multiple tickers are bought on the same day, capital is split using the same
mean-variance optimizer as the live "Allocate" step
(models.portfolio_optimizer), computed point-in-time from price history up
to and including that day only - never future data. A stop-loss, a
per-position budget cap, and a max-drawdown circuit breaker (algotrading.risk)
are applied identically to the live strategy.
"""

import pandas as pd

from .. import risk
from ..analysis.screener import rank_eligible_tickers
from ..models import ml_signals
from ..models.portfolio_optimizer import compute_returns, optimize_weights
from ..models.signals import score_row
from .metrics import Metrics, compute_metrics
from .portfolio import Portfolio


def run_backtest(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    lookback_days: int,
    min_avg_dollar_volume: float,
    max_candidates: int,
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
    optimization_lookback_days: int = 126,
    max_weight_per_position: float = 0.4,
    stop_loss_pct: float = 0.10,
    max_position_pct: float = 0.30,
    max_drawdown_pct: float = 0.25,
) -> tuple[Metrics, list[float]]:
    aligned = _align_indicator_frames(indicator_frames, lookback_days)
    if not aligned:
        return compute_metrics([capital]), [capital]

    portfolio = Portfolio(cash=capital)
    dates = next(iter(aligned.values())).index

    for date in dates:
        day_prices = {ticker: float(df.loc[date, "close"]) for ticker, df in aligned.items()}

        for ticker in list(portfolio.positions):
            if ticker not in aligned:
                continue
            signal, _ = score_row(aligned[ticker].loc[date], rsi_oversold, rsi_overbought, ml_bundle)
            stopped_out = risk.stop_loss_triggered(
                portfolio.cost_basis.get(ticker), day_prices[ticker], stop_loss_pct
            )
            if signal == "sell" or stopped_out:
                portfolio.sell(ticker, portfolio.positions[ticker], day_prices[ticker])

        eligible_today = rank_eligible_tickers(
            aligned, date, capital=capital, min_avg_dollar_volume=min_avg_dollar_volume, max_candidates=max_candidates
        )
        buy_candidates = [
            ticker
            for ticker in eligible_today
            if ticker not in portfolio.positions
            and score_row(aligned[ticker].loc[date], rsi_oversold, rsi_overbought, ml_bundle)[0] == "buy"
        ]
        if buy_candidates and portfolio.cash > 0 and not risk.drawdown_breached(portfolio, day_prices, max_drawdown_pct):
            weights = None
            if len(buy_candidates) >= 2:
                buy_returns = compute_returns(
                    {ticker: aligned[ticker].loc[:date, "close"] for ticker in buy_candidates},
                    optimization_lookback_days,
                )
                weights = optimize_weights(buy_returns, max_weight_per_position) or None
            if weights is None:
                weights = {ticker: 1.0 / len(buy_candidates) for ticker in buy_candidates}

            cash_to_split = portfolio.cash  # fixed snapshot - portfolio.buy() below mutates portfolio.cash
            current_equity = portfolio.market_value(day_prices)
            for ticker in buy_candidates:
                budget = risk.capped_budget(cash_to_split * weights.get(ticker, 0.0), current_equity, max_position_pct)
                shares = int(budget // day_prices[ticker])
                if shares > 0:
                    portfolio.buy(ticker, shares, day_prices[ticker])

        portfolio.record_equity(day_prices)

    metrics = compute_metrics(portfolio.equity_curve)
    return metrics, portfolio.equity_curve


def _align_indicator_frames(indicator_frames: dict[str, pd.DataFrame], lookback_days: int) -> dict[str, pd.DataFrame]:
    aligned = {}
    for ticker, df in indicator_frames.items():
        clean = df.dropna(subset=["sma_50", "rsi_14", "macd_diff", "momentum_63d", "avg_dollar_volume_20"])
        if clean.empty:
            continue
        aligned[ticker] = clean.tail(lookback_days)

    if not aligned:
        return {}

    common_index = None
    for df in aligned.values():
        common_index = df.index if common_index is None else common_index.intersection(df.index)

    return {ticker: df.loc[common_index] for ticker, df in aligned.items()}
