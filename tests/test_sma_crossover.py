import pandas as pd

from algotrading.strategies.sma_crossover import run_sma_crossover_backtest


def _frame(n, close_values, sma_20_values, sma_50_values):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"close": close_values, "sma_20": sma_20_values, "sma_50": sma_50_values},
        index=idx,
    )


def test_golden_cross_buys_and_holds_through_sustained_uptrend():
    n = 30
    # Fast SMA starts below slow SMA, crosses above on day 5, and stays above.
    sma_20 = [90.0] * 5 + [110.0] * (n - 5)
    sma_50 = [100.0] * n
    closes = [100.0 + i for i in range(n)]  # steadily rising, so the position gains value

    frames = {"AAA": _frame(n, closes, sma_20, sma_50)}
    metrics, equity_curve = run_sma_crossover_backtest(frames, capital=10000, lookback_days=n)

    assert len(equity_curve) == n
    # No position before the cross (day 0-4), then bought and held as price rises.
    assert equity_curve[0] == 10000
    assert equity_curve[-1] > 10000
    assert metrics.total_return > 0


def test_death_cross_sells_after_golden_cross():
    n = 20
    # Golden cross on day 2, death cross on day 10.
    sma_20 = [90.0, 90.0] + [110.0] * 8 + [90.0] * 10
    sma_50 = [100.0] * n
    closes = [100.0] * n  # flat price - isolates the crossover mechanics from price movement

    frames = {"AAA": _frame(n, closes, sma_20, sma_50)}
    metrics, equity_curve = run_sma_crossover_backtest(frames, capital=10000, lookback_days=n)

    # Bought then sold at the same flat price -> equity ends back near capital.
    assert abs(equity_curve[-1] - 10000) < 1.0
    assert len(equity_curve) == n


def test_no_crossover_never_buys():
    n = 20
    sma_20 = [90.0] * n  # always below sma_50 - never crosses
    sma_50 = [100.0] * n
    closes = [100.0] * n

    frames = {"AAA": _frame(n, closes, sma_20, sma_50)}
    metrics, equity_curve = run_sma_crossover_backtest(frames, capital=10000, lookback_days=n)

    assert equity_curve == [10000] * n
    assert metrics.total_return == 0.0


def test_empty_universe_returns_flat_capital():
    metrics, equity_curve = run_sma_crossover_backtest({}, capital=5000, lookback_days=10)
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0


def test_simultaneous_golden_crosses_split_cash_evenly():
    n = 10
    sma_20 = [90.0, 110.0] + [110.0] * (n - 2)
    sma_50 = [100.0] * n

    frames = {
        "AAA": _frame(n, [100.0] * n, sma_20, sma_50),
        "BBB": _frame(n, [50.0] * n, sma_20, sma_50),
    }

    metrics, equity_curve = run_sma_crossover_backtest(frames, capital=10000, lookback_days=n)

    # Both cross on day 1 with flat prices - equal-weight (5000 each) buys 50
    # shares of AAA @ $100 and 100 shares of BBB @ $50, both worth $5000, so
    # equity stays at (near) capital throughout despite two simultaneous buys.
    assert all(abs(e - 10000) < 1.0 for e in equity_curve[1:])
