"""Forward paper-trading: advances the persisted portfolio by one real trading day.

Reuses the same Portfolio bookkeeping as the backtest engine, but applies a
single day's worth of signals against today's actual latest prices, so the
paper portfolio accumulates real trading-day-over-trading-day history without
needing a broker connection.
"""

from ..analysis.screener import Candidate
from ..backtest.portfolio import Portfolio
from ..models import ml_signals
from ..models.signals import score_all


def advance_day(
    portfolio: Portfolio,
    candidates: list[Candidate],
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
) -> Portfolio:
    signals = score_all(candidates, rsi_oversold, rsi_overbought, ml_bundle)
    prices = {c.ticker: c.last_close for c in candidates}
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
        budget = portfolio.cash / len(buy_tickers)
        for ticker in buy_tickers:
            shares = int(budget // prices[ticker])
            if shares > 0:
                portfolio.buy(ticker, shares, prices[ticker])

    portfolio.record_equity(prices)
    return portfolio
