import pandas as pd

from algotrading.strategies.mean_reversion import run_mean_reversion_backtest


def _frame(closes, rsi_values):
    n = len(closes)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"close": closes, "rsi_14": rsi_values}, index=idx)


def test_mean_reversion_buys_oversold_and_sells_on_bounce():
    closes = [100, 100, 100, 105, 110, 115, 115, 115]
    rsi = [50, 50, 20, 20, 20, 60, 60, 60]  # oversold at day 2, bounces to overbought at day 5
    frames = {"AAA": _frame(closes, rsi)}

    metrics, equity_curve = run_mean_reversion_backtest(
        frames, capital=10000, lookback_days=len(closes), rsi_buy=25, rsi_sell=55,
    )

    assert len(equity_curve) == len(closes)
    # Bought at $100 (day 2), sold at $115 (day 5) - a real gain.
    assert equity_curve[-1] > 10000
    assert metrics.total_return > 0


def test_mean_reversion_never_buys_without_an_oversold_reading():
    n = 10
    closes = [100.0 + i for i in range(n)]
    rsi = [50.0] * n  # never dips into oversold territory
    frames = {"AAA": _frame(closes, rsi)}

    metrics, equity_curve = run_mean_reversion_backtest(
        frames, capital=10000, lookback_days=n, rsi_buy=25, rsi_sell=55,
    )

    assert equity_curve == [10000] * n
    assert metrics.total_return == 0.0


def test_mean_reversion_respects_custom_thresholds():
    # RSI of 35 shouldn't trigger a buy at the default-ish threshold of 25,
    # but should at a looser threshold of 40.
    n = 5
    closes = [100.0] * n
    rsi = [35.0] * n
    frames = {"AAA": _frame(closes, rsi)}

    _, strict_equity = run_mean_reversion_backtest(frames, capital=10000, lookback_days=n, rsi_buy=25, rsi_sell=55)
    _, loose_equity = run_mean_reversion_backtest(frames, capital=10000, lookback_days=n, rsi_buy=40, rsi_sell=55)

    assert strict_equity == [10000] * n  # never bought
    assert loose_equity[0] == 10000  # bought on day 0, flat price after
    assert abs(loose_equity[-1] - 10000) < 1.0


def test_mean_reversion_empty_universe_returns_flat_capital():
    metrics, equity_curve = run_mean_reversion_backtest(
        {}, capital=5000, lookback_days=10, rsi_buy=25, rsi_sell=55,
    )
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0
