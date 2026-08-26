"""Ranks a universe down to a candidate list sized appropriately for the given capital.

Scoring is a simple momentum+trend score: positive trend (price above its 50-day
average) and stronger recent momentum rank higher. Candidates are filtered for
liquidity and for being affordable given the capital amount, then capped to
max_candidates so each resulting position is meaningfully sized.

`build_candidates` ranks using each ticker's latest (most recent) indicator row,
for the "today" report/allocation. `rank_eligible_tickers` applies the exact
same filter+rank logic to a single historical date, so the backtest engine can
re-screen the eligible buy pool day by day instead of only ever trading the
stocks that happen to look good today.
"""

from dataclasses import dataclass

import pandas as pd


@dataclass
class Candidate:
    ticker: str
    last_close: float
    momentum_63d: float
    trend_score: float
    rsi_14: float
    avg_dollar_volume_20: float
    indicators: pd.DataFrame


def _passes_filters(row: pd.Series, capital: float, min_avg_dollar_volume: float) -> bool:
    if pd.isna(row["avg_dollar_volume_20"]) or row["avg_dollar_volume_20"] < min_avg_dollar_volume:
        return False
    if row["close"] > capital:
        return False  # can't afford a single share
    return True


def _rank_key(row: pd.Series) -> tuple[float, float]:
    trend_score = 1.0 if row["close"] > row["sma_50"] else -1.0
    momentum = row["momentum_63d"]
    momentum = 0.0 if pd.isna(momentum) else float(momentum)
    return trend_score, momentum


def build_candidates(
    indicator_frames: dict[str, pd.DataFrame],
    capital: float,
    min_avg_dollar_volume: float,
    max_candidates: int,
) -> list[Candidate]:
    scored = []

    for ticker, ind in indicator_frames.items():
        if ind.empty:
            continue

        last = ind.iloc[-1]
        if not _passes_filters(last, capital, min_avg_dollar_volume):
            continue

        trend_score, momentum = _rank_key(last)

        scored.append(
            Candidate(
                ticker=ticker,
                last_close=float(last["close"]),
                momentum_63d=momentum,
                trend_score=trend_score,
                rsi_14=float(last["rsi_14"]),
                avg_dollar_volume_20=float(last["avg_dollar_volume_20"]),
                indicators=ind,
            )
        )

    scored.sort(key=lambda c: (c.trend_score, c.momentum_63d), reverse=True)
    return scored[:max_candidates]


def rank_eligible_tickers(
    frames: dict[str, pd.DataFrame],
    date,
    capital: float,
    min_avg_dollar_volume: float,
    max_candidates: int,
) -> list[str]:
    """Same filter+rank logic as build_candidates, evaluated at a single
    historical date using only data available as of that date (every
    indicator is a backward-looking rolling stat, so this is point-in-time
    correct - no lookahead)."""
    scored = []

    for ticker, df in frames.items():
        if date not in df.index:
            continue
        row = df.loc[date]
        if not _passes_filters(row, capital, min_avg_dollar_volume):
            continue
        trend_score, momentum = _rank_key(row)
        scored.append((trend_score, momentum, ticker))

    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [ticker for _, _, ticker in scored[:max_candidates]]
