import pandas as pd

from algotrading.strategies.momentum_rotation import run_momentum_rotation_backtest


def _frame(closes, momentum_values):
    n = len(closes)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame({"close": closes, "momentum_63d": momentum_values}, index=idx)


def test_momentum_rotation_picks_top_n_by_momentum_not_price():
    n = 10
    # AAA/BBB rise, CCC declines - momentum ranking should exclude CCC even
    # though nothing about price alone distinguishes the selection logic.
    aaa_closes = [100.0 * (1.02**i) for i in range(n)]
    bbb_closes = [100.0 * (1.02**i) for i in range(n)]
    ccc_closes = [100.0 * (0.98**i) for i in range(n)]

    frames = {
        "AAA": _frame(aaa_closes, [0.3] * n),
        "BBB": _frame(bbb_closes, [0.2] * n),
        "CCC": _frame(ccc_closes, [0.05] * n),  # lowest momentum - should be excluded
    }

    metrics, equity_curve = run_momentum_rotation_backtest(
        frames, capital=10000, lookback_days=n, top_n=2, rebalance_days=100, max_position_pct=1.0,
    )

    expected = 10000 * (1.02 ** (n - 1))
    # If CCC (declining) had wrongly been included instead of AAA/BBB, final
    # equity would be well below this.
    assert abs(equity_curve[-1] - expected) < expected * 0.03


def test_momentum_rotation_switches_holdings_when_ranking_flips():
    n = 10
    rebalance_days = 5
    # AAA ranks highest for days 0-4, then falls; BBB ranks lowest for days
    # 0-4, then becomes highest at the day-5 rebalance.
    momentum_aaa = [0.3] * 5 + [0.1] * 5
    momentum_bbb = [0.1] * 5 + [0.3] * 5

    # AAA is flat then crashes after day 5 (once it should no longer be held).
    # BBB is flat then rallies after day 5 (once it should become the holding).
    aaa_closes = [100.0] * 5 + [100.0 * (0.9**i) for i in range(1, 6)]
    bbb_closes = [100.0] * 5 + [100.0 * (1.15**i) for i in range(1, 6)]

    frames = {
        "AAA": _frame(aaa_closes, momentum_aaa),
        "BBB": _frame(bbb_closes, momentum_bbb),
    }

    metrics, equity_curve = run_momentum_rotation_backtest(
        frames, capital=10000, lookback_days=n, top_n=1, rebalance_days=rebalance_days, max_position_pct=1.0,
    )

    # If the rotation correctly dropped AAA and picked up BBB at day 5, final
    # equity tracks BBB's rally. If it wrongly stayed in AAA, it would track
    # AAA's crash instead and end up well below capital.
    assert equity_curve[-1] > 10000


def test_momentum_rotation_empty_universe_returns_flat_capital():
    metrics, equity_curve = run_momentum_rotation_backtest(
        {}, capital=5000, lookback_days=10, top_n=3, rebalance_days=21,
    )
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0
