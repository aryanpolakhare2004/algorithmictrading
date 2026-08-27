import numpy as np
import pandas as pd

from algotrading.models.portfolio_optimizer import compute_returns, optimize_weights


def _price_series(n, seed, daily_mean, daily_std, start=100.0):
    rng = np.random.default_rng(seed)
    returns = rng.normal(daily_mean, daily_std, size=n)
    prices = start * np.cumprod(1 + returns)
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(prices, index=idx)


def test_compute_returns_aligns_common_index_and_drops_short_series():
    long_a = _price_series(100, seed=1, daily_mean=0.0005, daily_std=0.01)
    long_b = _price_series(100, seed=2, daily_mean=0.0005, daily_std=0.01)
    too_short = _price_series(10, seed=3, daily_mean=0.0005, daily_std=0.01)

    returns = compute_returns({"A": long_a, "B": long_b, "SHORT": too_short}, lookback_days=90)

    assert set(returns.columns) == {"A", "B"}
    assert len(returns) > 0
    # No NaNs after alignment.
    assert not returns.isna().any(axis=None)


def test_optimize_weights_favors_higher_sharpe_asset():
    # Deterministic (not random-sampled) returns so the Sharpe ranking is
    # unambiguous: LOW_VOL has a small, very consistent positive drift;
    # HIGH_VOL has the same mean but swings wildly around it.
    n = 252
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    low_vol = np.tile([0.0011, 0.0009], n // 2)  # mean=0.001, tiny std
    high_vol = np.tile([0.05, -0.048], n // 2)  # mean=0.001, huge std
    returns = pd.DataFrame({"LOW_VOL": low_vol, "HIGH_VOL": high_vol}, index=idx)

    weights = optimize_weights(returns, max_weight_per_position=1.0)

    assert weights["LOW_VOL"] > weights["HIGH_VOL"]
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_optimize_weights_respects_max_weight_cap():
    a = _price_series(300, seed=20, daily_mean=0.001, daily_std=0.005)
    b = _price_series(300, seed=21, daily_mean=0.0001, daily_std=0.02)

    returns = compute_returns({"A": a, "B": b}, lookback_days=252)
    weights = optimize_weights(returns, max_weight_per_position=0.6)

    assert all(w <= 0.6 + 1e-6 for w in weights.values())
    assert abs(sum(weights.values()) - 1.0) < 1e-6


def test_optimize_weights_relaxes_infeasible_cap_to_equal_weight():
    frames = {
        f"T{i}": _price_series(60, seed=100 + i, daily_mean=0.0005, daily_std=0.01) for i in range(3)
    }
    returns = compute_returns(frames, lookback_days=50)

    # cap * n = 0.2 * 3 = 0.6 < 1.0 -> mathematically infeasible, must relax to equal weight
    weights = optimize_weights(returns, max_weight_per_position=0.2)

    assert len(weights) == 3
    for w in weights.values():
        assert abs(w - 1.0 / 3) < 1e-6


def test_optimize_weights_single_ticker_gets_full_weight():
    a = _price_series(300, seed=30, daily_mean=0.0005, daily_std=0.01)
    returns = compute_returns({"A": a}, lookback_days=252)

    weights = optimize_weights(returns, max_weight_per_position=0.4)
    assert weights == {"A": 1.0}


def test_optimize_weights_empty_returns_empty_dict():
    assert optimize_weights(pd.DataFrame(), max_weight_per_position=0.4) == {}
