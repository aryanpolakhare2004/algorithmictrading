import pandas as pd

from algotrading.analysis.screener import Candidate
from algotrading.backtest.portfolio import Portfolio
from algotrading.papertrade.engine import advance_day


def _candidate(ticker, close_values, sma_50_values):
    n = len(close_values)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "close": close_values,
            "sma_50": sma_50_values,
            "rsi_14": [50.0] * n,
            "macd_diff": [1.0] * n,
            "momentum_63d": [0.05] * n,
            "avg_dollar_volume_20": [10_000_000.0] * n,
        },
        index=idx,
    )
    return Candidate(
        ticker=ticker,
        last_close=close_values[-1],
        momentum_63d=0.05,
        trend_score=1.0,
        rsi_14=50.0,
        avg_dollar_volume_20=10_000_000.0,
        indicators=df,
    )


def test_advance_day_buys_and_records_equity():
    aaa = _candidate("AAA", [100.0] * 5, [95.0] * 5)
    portfolio = Portfolio(cash=10000.0)

    portfolio = advance_day(portfolio, [aaa], rsi_oversold=30, rsi_overbought=70)

    assert portfolio.positions.get("AAA") == 100  # 10000 // 100
    assert len(portfolio.equity_curve) == 1
    assert portfolio.equity_curve[-1] == 10000.0


def test_advance_day_splits_simultaneous_buys_by_weight_not_sequential_depletion():
    # Regression test: with too little history for the optimizer, both
    # tickers fall back to equal weight. The bug being guarded against reads
    # portfolio.cash *after* the first buy already mutated it, starving the
    # second ticker processed in the loop.
    aaa = _candidate("AAA", [100.0] * 5, [95.0] * 5)
    bbb = _candidate("BBB", [50.0] * 5, [45.0] * 5)

    portfolio = Portfolio(cash=10000.0)
    portfolio = advance_day(portfolio, [aaa, bbb], rsi_oversold=30, rsi_overbought=70)

    cost_aaa = portfolio.positions.get("AAA", 0) * 100.0
    cost_bbb = portfolio.positions.get("BBB", 0) * 50.0

    assert portfolio.positions.get("AAA", 0) > 0
    assert portfolio.positions.get("BBB", 0) > 0
    assert abs(cost_aaa - cost_bbb) < 0.15 * max(cost_aaa, cost_bbb)


def test_advance_day_sells_on_sell_signal():
    n = 10
    half = n // 2
    closes = [100.0] * n
    sma_50 = [95.0] * half + [105.0] * half
    macd_diff = [1.0] * half + [-1.0] * half
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "close": closes,
            "sma_50": sma_50,
            "rsi_14": [50.0] * n,
            "macd_diff": macd_diff,
            "momentum_63d": [0.05] * n,
            "avg_dollar_volume_20": [10_000_000.0] * n,
        },
        index=idx,
    )
    candidate = Candidate(
        ticker="AAA", last_close=100.0, momentum_63d=-0.05, trend_score=-1.0,
        rsi_14=50.0, avg_dollar_volume_20=10_000_000.0, indicators=df,
    )

    portfolio = Portfolio(cash=0.0, positions={"AAA": 50})
    portfolio = advance_day(portfolio, [candidate], rsi_oversold=30, rsi_overbought=70)

    assert "AAA" not in portfolio.positions
    assert portfolio.cash == 5000.0
