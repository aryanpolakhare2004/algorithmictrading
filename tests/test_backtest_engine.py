import pandas as pd

from algotrading.backtest.engine import run_backtest


def _frame(n, close_values, sma_50_values, rsi_values, macd_diff_values, avg_dollar_volume=10_000_000.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "close": close_values,
            "sma_50": sma_50_values,
            "rsi_14": rsi_values,
            "macd_diff": macd_diff_values,
            "momentum_63d": [0.05] * n,  # positive, so it never blocks a buy on its own
            "avg_dollar_volume_20": [avg_dollar_volume] * n,
        },
        index=idx,
    )


def test_backtest_buys_and_holds_on_sustained_buy_signal():
    n = 40
    closes = [100.0 + i for i in range(n)]  # steadily rising
    sma_50 = [c - 5 for c in closes]  # close always above sma_50
    rsi = [50.0] * n  # neutral, no RSI contribution
    macd_diff = [1.0] * n  # always positive

    frames = {"AAPL": _frame(n, closes, sma_50, rsi, macd_diff)}

    metrics, equity_curve = run_backtest(
        frames,
        capital=10000,
        lookback_days=n,
        min_avg_dollar_volume=1_000_000,
        max_candidates=8,
        rsi_oversold=30,
        rsi_overbought=70,
    )

    assert len(equity_curve) == n
    assert equity_curve[-1] > 10000
    assert metrics.total_return > 0


def test_backtest_sells_when_signal_flips_to_sell():
    n = 20
    half = n // 2
    closes = [100.0] * n
    sma_50 = [95.0] * half + [105.0] * half
    macd_diff = [1.0] * half + [-1.0] * half
    rsi = [50.0] * n

    frames = {"AAPL": _frame(n, closes, sma_50, rsi, macd_diff)}

    metrics, equity_curve = run_backtest(
        frames,
        capital=10000,
        lookback_days=n,
        min_avg_dollar_volume=1_000_000,
        max_candidates=8,
        rsi_oversold=30,
        rsi_overbought=70,
    )

    assert abs(equity_curve[-1] - 10000) < 1.0
    assert len(equity_curve) == n


def test_backtest_excludes_illiquid_ticker_from_buying():
    n = 30
    closes = [100.0] * n
    sma_50 = [90.0] * n  # always uptrend
    macd_diff = [1.0] * n  # always bullish
    rsi = [50.0] * n

    illiquid = _frame(n, closes, sma_50, rsi, macd_diff, avg_dollar_volume=100.0)
    frames = {"THIN": illiquid}

    metrics, equity_curve = run_backtest(
        frames,
        capital=10000,
        lookback_days=n,
        min_avg_dollar_volume=1_000_000,  # THIN's volume is far below this
        max_candidates=8,
        rsi_oversold=30,
        rsi_overbought=70,
    )

    # Never eligible to buy, so capital just sits as cash the whole time.
    assert equity_curve == [10000] * n


def test_backtest_splits_same_day_buys_by_weight_not_sequential_cash_depletion():
    # Regression test: two tickers signaling "buy" on the same day must each
    # get their budget computed against the ORIGINAL cash pool for that
    # rebalance, not against whatever cash is left after buying the ticker
    # processed just before them in the loop.
    n = 40
    growth = 1.01
    closes_a = [100.0 * (growth**i) for i in range(n)]
    closes_b = [50.0 * (growth**i) for i in range(n)]  # same % growth, different price scale
    sma_50_a = [c * 0.95 for c in closes_a]
    sma_50_b = [c * 0.95 for c in closes_b]
    rsi = [50.0] * n
    macd_diff = [1.0] * n

    frames = {
        "AAA": _frame(n, closes_a, sma_50_a, rsi, macd_diff),
        "BBB": _frame(n, closes_b, sma_50_b, rsi, macd_diff),
    }

    capital = 10000
    metrics, equity_curve = run_backtest(
        frames,
        capital=capital,
        lookback_days=n,
        min_avg_dollar_volume=1_000_000,
        max_candidates=8,
        rsi_oversold=30,
        rsi_overbought=70,
        max_position_pct=1.0,  # uncapped - this test is about cash-splitting, not the position cap
    )

    expected_growth = closes_a[-1] / closes_a[0]
    # If capital were correctly split ~evenly and fully invested, equity grows
    # by ~expected_growth. The sequential-cash-depletion bug would leave a
    # large chunk of capital idle, growing equity by noticeably less.
    assert equity_curve[-1] >= capital * expected_growth * 0.97


def test_backtest_stop_loss_forces_sell_that_rule_signal_alone_would_not():
    n = 10
    closes = [100, 70, 90, 95, 100, 105, 110, 115, 120, 125]
    sma_50 = [c * 0.5 for c in closes]  # always bullish trend - rule never signals "sell"
    rsi = [50.0] * n
    macd_diff = [1.0] * n
    avg_dollar_volume = [10_000_000.0] * n
    avg_dollar_volume[1] = 100.0  # illiquid only on the crash day - blocks a same-day rebuy

    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    frame = pd.DataFrame(
        {
            "close": closes,
            "sma_50": sma_50,
            "rsi_14": rsi,
            "macd_diff": macd_diff,
            "momentum_63d": [0.05] * n,
            "avg_dollar_volume_20": avg_dollar_volume,
        },
        index=idx,
    )
    frames = {"AAA": frame}

    common_kwargs = dict(
        capital=10000, lookback_days=n, min_avg_dollar_volume=1_000_000, max_candidates=8,
        rsi_oversold=30, rsi_overbought=70, max_position_pct=1.0,
    )

    _, equity_with_stop_loss = run_backtest(frames, stop_loss_pct=0.10, **common_kwargs)
    _, equity_without_stop_loss = run_backtest(frames, stop_loss_pct=1.0, **common_kwargs)

    # V-shaped crash + immediate rebound, with the crash day also illiquid (blocking a
    # same-day rebuy): the stop-loss locks in the crash-day sale and only buys back
    # after the rebound has already happened, at a worse price - a real, measurable
    # difference versus holding straight through (rule signal never says "sell" here).
    assert equity_with_stop_loss[-1] < equity_without_stop_loss[-1] * 0.9


def test_backtest_drawdown_breaker_blocks_new_buys():
    n = 10
    closes = [100.0 + i for i in range(n)]  # steadily rising - would grow equity if invested
    sma_50 = [c - 5 for c in closes]  # always uptrend, always eligible/buy-signaling
    rsi = [50.0] * n
    macd_diff = [1.0] * n

    frames = {"AAA": _frame(n, closes, sma_50, rsi, macd_diff)}

    common_kwargs = dict(
        capital=10000, lookback_days=n, min_avg_dollar_volume=1_000_000, max_candidates=8,
        rsi_oversold=30, rsi_overbought=70,
    )

    # max_drawdown_pct=0.0 means *any* non-positive drawdown (i.e. every day, since
    # equity can never exceed the day-0 peak before a purchase happens) blocks buying -
    # simulates the breaker being permanently tripped.
    _, equity_breached = run_backtest(frames, max_drawdown_pct=0.0, **common_kwargs)
    _, equity_normal = run_backtest(frames, max_drawdown_pct=0.25, **common_kwargs)

    # With the breaker effectively always tripped, capital never gets invested at all.
    assert equity_breached == [10000] * n
    assert equity_normal[-1] > equity_normal[0]


def test_backtest_with_no_candidates_returns_flat_capital():
    metrics, equity_curve = run_backtest(
        {}, capital=5000, lookback_days=10, min_avg_dollar_volume=1_000_000, max_candidates=8,
        rsi_oversold=30, rsi_overbought=70,
    )
    assert equity_curve == [5000]
    assert metrics.total_return == 0.0
