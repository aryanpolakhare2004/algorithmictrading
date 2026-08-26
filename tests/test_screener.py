import pandas as pd

from algotrading.analysis.screener import build_candidates, rank_eligible_tickers


def _frame(n, close, sma_50, momentum_63d, avg_dollar_volume, rsi=50.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.DataFrame(
        {
            "close": [close] * n,
            "sma_50": [sma_50] * n,
            "rsi_14": [rsi] * n,
            "avg_dollar_volume_20": [avg_dollar_volume] * n,
            "momentum_63d": [momentum_63d] * n,
        },
        index=idx,
    )


def test_build_candidates_filters_illiquid_and_unaffordable():
    frames = {
        "GOOD": _frame(70, close=100.0, sma_50=90.0, momentum_63d=0.1, avg_dollar_volume=10_000_000),
        "ILLIQUID": _frame(70, close=100.0, sma_50=90.0, momentum_63d=0.1, avg_dollar_volume=100),
        "TOO_EXPENSIVE": _frame(70, close=999999.0, sma_50=90.0, momentum_63d=0.1, avg_dollar_volume=10_000_000),
    }

    candidates = build_candidates(frames, capital=10000, min_avg_dollar_volume=1_000_000, max_candidates=8)

    tickers = {c.ticker for c in candidates}
    assert tickers == {"GOOD"}


def test_build_candidates_ranks_by_trend_then_momentum():
    frames = {
        "UPTREND_STRONG": _frame(70, close=100.0, sma_50=90.0, momentum_63d=0.3, avg_dollar_volume=10_000_000),
        "UPTREND_WEAK": _frame(70, close=100.0, sma_50=90.0, momentum_63d=0.05, avg_dollar_volume=10_000_000),
        "DOWNTREND": _frame(70, close=100.0, sma_50=110.0, momentum_63d=0.5, avg_dollar_volume=10_000_000),
    }

    candidates = build_candidates(frames, capital=10000, min_avg_dollar_volume=1_000_000, max_candidates=8)

    assert [c.ticker for c in candidates] == ["UPTREND_STRONG", "UPTREND_WEAK", "DOWNTREND"]


def test_build_candidates_respects_max_candidates_cap():
    frames = {
        f"T{i}": _frame(70, close=100.0, sma_50=90.0, momentum_63d=0.01 * i, avg_dollar_volume=10_000_000)
        for i in range(10)
    }

    candidates = build_candidates(frames, capital=10000, min_avg_dollar_volume=1_000_000, max_candidates=3)
    assert len(candidates) == 3


def test_rank_eligible_tickers_is_point_in_time():
    n = 5
    idx = pd.date_range("2024-01-01", periods=n, freq="B")
    # AAPL only becomes liquid enough on the last day.
    aapl = pd.DataFrame(
        {
            "close": [100.0] * n,
            "sma_50": [90.0] * n,
            "avg_dollar_volume_20": [100.0, 100.0, 100.0, 100.0, 5_000_000.0],
            "momentum_63d": [0.1] * n,
        },
        index=idx,
    )
    frames = {"AAPL": aapl}

    early = rank_eligible_tickers(frames, idx[0], capital=10000, min_avg_dollar_volume=1_000_000, max_candidates=8)
    late = rank_eligible_tickers(frames, idx[-1], capital=10000, min_avg_dollar_volume=1_000_000, max_candidates=8)

    assert early == []
    assert late == ["AAPL"]
