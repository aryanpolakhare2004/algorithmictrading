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

    portfolio = advance_day(portfolio, [aaa], rsi_oversold=30, rsi_overbought=70, max_position_pct=1.0)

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


def test_advance_day_stop_loss_forces_a_repositioning_that_rule_signal_alone_would_not():
    idx = pd.date_range("2024-01-01", periods=1, freq="B")
    df = pd.DataFrame(
        {
            "close": [80.0], "sma_50": [40.0], "rsi_14": [50.0], "macd_diff": [1.0],
            "momentum_63d": [0.05], "avg_dollar_volume_20": [10_000_000.0],
        },
        index=idx,
    )
    candidate = Candidate(
        ticker="AAA", last_close=80.0, momentum_63d=0.05, trend_score=1.0,
        rsi_14=50.0, avg_dollar_volume_20=10_000_000.0, indicators=df,
    )

    # Held at a cost basis of $100; current price $80 is a 20% drop, past the
    # default 10% stop-loss - but the rule signal here scores "buy" (bullish
    # trend/macd/momentum, neutral RSI), never "sell".
    portfolio_without_stop_loss = Portfolio(cash=0.0, positions={"AAA": 50}, cost_basis={"AAA": 100.0})
    result_without = advance_day(
        portfolio_without_stop_loss, [candidate], rsi_oversold=30, rsi_overbought=70, stop_loss_pct=1.0
    )
    # A "buy" signal for an already-held ticker is a no-op - unchanged.
    assert result_without.positions.get("AAA") == 50
    assert result_without.cost_basis.get("AAA") == 100.0

    portfolio_with_stop_loss = Portfolio(cash=0.0, positions={"AAA": 50}, cost_basis={"AAA": 100.0})
    result_with = advance_day(
        portfolio_with_stop_loss, [candidate], rsi_oversold=30, rsi_overbought=70, stop_loss_pct=0.10
    )
    # The stop-loss force-sells at the crashed price; the re-buy is capped by
    # max_position_pct, so exposure shrinks - proof the stop-loss (not the rule)
    # drove this, since the rule signal never says "sell" here.
    assert result_with.positions.get("AAA") != 50
    assert result_with.cost_basis.get("AAA") == 80.0


def test_advance_day_drawdown_breaker_blocks_new_buys():
    aaa = _candidate("AAA", [100.0] * 5, [95.0] * 5)  # sustained buy signal, not yet held

    portfolio_in_drawdown = Portfolio(cash=5000.0, peak_equity=10000.0)  # 50% below peak
    blocked = advance_day(portfolio_in_drawdown, [aaa], rsi_oversold=30, rsi_overbought=70, max_drawdown_pct=0.25)
    assert blocked.positions == {}

    portfolio_recovered = Portfolio(cash=5000.0, peak_equity=10000.0)
    allowed = advance_day(portfolio_recovered, [aaa], rsi_oversold=30, rsi_overbought=70, max_drawdown_pct=1.0)
    assert allowed.positions.get("AAA", 0) > 0
