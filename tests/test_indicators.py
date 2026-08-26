import numpy as np
import pandas as pd

from algotrading.analysis.indicators import add_indicators


def _fake_ohlcv(n=120, start=100.0, drift=0.2, seed=0):
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=drift, scale=1.0, size=n)
    close = start + np.cumsum(steps)
    close = np.clip(close, 1.0, None)
    high = close + rng.uniform(0.1, 1.0, size=n)
    low = close - rng.uniform(0.1, 1.0, size=n)
    open_ = close + rng.uniform(-0.5, 0.5, size=n)
    volume = rng.integers(1_000_000, 5_000_000, size=n)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=idx
    )


def test_add_indicators_adds_expected_columns():
    df = _fake_ohlcv()
    out = add_indicators(df)

    for col in [
        "sma_20", "sma_50", "ema_12", "ema_26", "macd", "macd_signal", "rsi_14",
        "bb_high", "bb_low", "atr_14", "avg_dollar_volume_20", "momentum_63d",
    ]:
        assert col in out.columns

    assert len(out) == len(df)
    # RSI should be bounded between 0 and 100 where defined
    valid_rsi = out["rsi_14"].dropna()
    assert (valid_rsi >= 0).all() and (valid_rsi <= 100).all()


def test_avg_dollar_volume_matches_manual_calc():
    df = _fake_ohlcv()
    out = add_indicators(df)
    expected = (df["close"] * df["volume"]).rolling(20).mean()
    pd.testing.assert_series_equal(out["avg_dollar_volume_20"], expected, check_names=False)


def test_momentum_63d_matches_manual_calc():
    df = _fake_ohlcv()
    out = add_indicators(df)
    expected = df["close"] / df["close"].shift(63) - 1
    pd.testing.assert_series_equal(out["momentum_63d"], expected, check_names=False)
