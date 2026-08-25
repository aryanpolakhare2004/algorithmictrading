"""Ranks the universe down to a candidate list sized appropriately for the given capital.

Scoring is a simple momentum+trend score: positive trend (price above its 50-day
average) and stronger recent momentum rank higher. Candidates are filtered for
liquidity and for being affordable given the capital amount, then capped to
max_candidates so each resulting position is meaningfully sized.
"""

from dataclasses import dataclass

import pandas as pd

from .indicators import add_indicators


@dataclass
class Candidate:
    ticker: str
    last_close: float
    momentum_63d: float
    trend_score: float
    rsi_14: float
    avg_dollar_volume_20: float
    indicators: pd.DataFrame


def build_candidates(
    history: dict[str, pd.DataFrame],
    capital: float,
    min_avg_dollar_volume: float,
    max_candidates: int,
) -> list[Candidate]:
    scored = []

    for ticker, df in history.items():
        if len(df) < 60:
            continue

        ind = add_indicators(df)
        last = ind.iloc[-1]

        if pd.isna(last["avg_dollar_volume_20"]) or last["avg_dollar_volume_20"] < min_avg_dollar_volume:
            continue
        if last["close"] > capital:
            continue  # can't afford a single share

        momentum_63d = (last["close"] / ind["close"].iloc[-63] - 1) if len(ind) >= 63 else 0.0
        trend_score = 1.0 if last["close"] > last["sma_50"] else -1.0

        scored.append(
            Candidate(
                ticker=ticker,
                last_close=float(last["close"]),
                momentum_63d=float(momentum_63d),
                trend_score=trend_score,
                rsi_14=float(last["rsi_14"]),
                avg_dollar_volume_20=float(last["avg_dollar_volume_20"]),
                indicators=ind,
            )
        )

    scored.sort(key=lambda c: (c.trend_score, c.momentum_63d), reverse=True)
    return scored[:max_candidates]
