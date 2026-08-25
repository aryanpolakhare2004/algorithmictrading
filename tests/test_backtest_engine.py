import pandas as pd

from algotrading.analysis.screener import Candidate
from algotrading.backtest.engine import run_backtest


def _candidate(ticker, n, close_values, sma_50_values, rsi_values, macd_diff_values):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    df = pd.DataFrame(
        {
            "close": close_values,
            "sma_50": sma_50_values,
            "rsi_14": rsi_values,
            "macd_diff": macd_diff_values,
        },
        index=idx,
    )
    return Candidate(
        ticker=ticker,
        last_close=close_values[-1],
        momentum_63d=0.0,
        trend_score=1.0,
        rsi_14=rsi_values[-1],
        avg_dollar_volume_20=10_000_000.0,
        indicators=df,
    )


def test_backtest_buys_and_holds_on_sustained_buy_signal():
    n = 40
    closes = [100.0 + i for i in range(n)]  # steadily rising
    sma_50 = [c - 5 for c in closes]  # close always above sma_50
    rsi = [50.0] * n  # neutral, no RSI contribution
    macd_diff = [1.0] * n  # always positive

    candidate = _candidate("AAPL", n, closes, sma_50, rsi, macd_diff)

    metrics, equity_curve = run_backtest(
        [candidate], capital=10000, lookback_days=n, rsi_oversold=30, rsi_overbought=70
    )

    assert len(equity_curve) == n
    # Bought and held a rising asset -> should end up worth more than starting capital.
    assert equity_curve[-1] > 10000
    assert metrics.total_return > 0


def test_backtest_sells_when_signal_flips_to_sell():
    n = 20
    half = n // 2
    closes = [100.0] * n
    # First half: strong buy (macd positive, above sma). Second half: strong sell.
    sma_50 = [95.0] * half + [105.0] * half
    macd_diff = [1.0] * half + [-1.0] * half
    rsi = [50.0] * n

    candidate = _candidate("AAPL", n, closes, sma_50, rsi, macd_diff)

    metrics, equity_curve = run_backtest(
        [candidate], capital=10000, lookback_days=n, rsi_oversold=30, rsi_overbought=70
    )

    # Flat prices throughout, so equity should stay ~flat (bought then sold at same price).
    assert abs(equity_curve[-1] - 10000) < 1.0
    assert len(equity_curve) == n


def test_backtest_with_no_candidates_returns_flat_capital():
    metrics, equity_curve = run_backtest([], capital=5000, lookback_days=10, rsi_oversold=30, rsi_overbought=70)
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0
