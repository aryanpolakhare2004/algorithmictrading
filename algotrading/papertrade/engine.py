"""Forward paper-trading: advances the persisted portfolio by one real trading day.

Reuses the same Portfolio bookkeeping as the backtest engine, but applies a
single day's worth of signals against today's actual latest prices, so the
paper portfolio accumulates real trading-day-over-trading-day history without
needing a broker connection. When multiple new positions are bought the same
day, capital is split via the same mean-variance optimizer used by the live
"Allocate" step and the backtest.
"""

from ..analysis.screener import Candidate
from ..backtest.portfolio import Portfolio
from ..models import ml_signals
from ..models.portfolio_optimizer import compute_returns, optimize_weights
from ..models.signals import score_all


def advance_day(
    portfolio: Portfolio,
    candidates: list[Candidate],
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
    optimization_lookback_days: int = 126,
    max_weight_per_position: float = 0.4,
) -> Portfolio:
    signals = score_all(candidates, rsi_oversold, rsi_overbought, ml_bundle)
    prices = {c.ticker: c.last_close for c in candidates}
    candidates_by_ticker = {c.ticker: c for c in candidates}
    signal_by_ticker = {s.ticker: s.signal for s in signals}

    for ticker in list(portfolio.positions):
        if signal_by_ticker.get(ticker) == "sell" and ticker in prices:
            portfolio.sell(ticker, portfolio.positions[ticker], prices[ticker])

    buy_tickers = [
        ticker
        for ticker, signal in signal_by_ticker.items()
        if signal == "buy" and ticker not in portfolio.positions
    ]
    if buy_tickers and portfolio.cash > 0:
        weights = None
        if len(buy_tickers) >= 2:
            buy_returns = compute_returns(
                {ticker: candidates_by_ticker[ticker].indicators["close"] for ticker in buy_tickers},
                optimization_lookback_days,
            )
            weights = optimize_weights(buy_returns, max_weight_per_position) or None
        if weights is None:
            weights = {ticker: 1.0 / len(buy_tickers) for ticker in buy_tickers}

        cash_to_split = portfolio.cash  # fixed snapshot - portfolio.buy() below mutates portfolio.cash
        for ticker in buy_tickers:
            budget = cash_to_split * weights.get(ticker, 0.0)
            shares = int(budget // prices[ticker])
            if shares > 0:
                portfolio.buy(ticker, shares, prices[ticker])

    portfolio.record_equity(prices)
    return portfolio
