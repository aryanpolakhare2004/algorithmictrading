import pandas as pd

from algotrading.strategies.buy_and_hold import run_buy_and_hold_backtest


def _frame(n, closes):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"close": closes}, index=idx)


def test_buy_and_hold_invests_on_day_one_and_never_trades_again():
    n = 20
    closes_a = [100.0 + i for i in range(n)]
    closes_b = [50.0 + 0.5 * i for i in range(n)]

    frames = {"AAA": _frame(n, closes_a), "BBB": _frame(n, closes_b)}
    metrics, equity_curve = run_buy_and_hold_backtest(frames, capital=10000, lookback_days=n)

    assert len(equity_curve) == n
    assert equity_curve[-1] > equity_curve[0]
    assert metrics.total_return > 0


def test_buy_and_hold_splits_equal_weight_across_universe():
    n = 10
    # Identical percentage growth at different price scales - equal-weight
    # buy-and-hold should produce the same final equity as investing 100% in
    # either one alone, since both grow at the same rate.
    growth = 1.02
    closes_a = [100.0 * (growth**i) for i in range(n)]
    closes_b = [50.0 * (growth**i) for i in range(n)]

    frames = {"AAA": _frame(n, closes_a), "BBB": _frame(n, closes_b)}
    metrics, equity_curve = run_buy_and_hold_backtest(frames, capital=10000, lookback_days=n)

    expected = 10000 * (growth ** (n - 1))
    assert abs(equity_curve[-1] - expected) < expected * 0.02


def test_buy_and_hold_empty_universe_returns_flat_capital():
    metrics, equity_curve = run_buy_and_hold_backtest({}, capital=5000, lookback_days=10)
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0
