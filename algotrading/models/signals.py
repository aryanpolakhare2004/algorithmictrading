"""Rule-based buy/sell/hold signal scoring.

Kept intentionally simple and transparent for the MVP: combines RSI extremes,
MACD crossover direction, and trend vs SMA-50 into one signal per candidate.
This module is the seam for a future ML classifier (train on the same
indicator feature set, swap score_candidate for a model.predict call).
"""

from dataclasses import dataclass
from typing import Literal

from ..analysis.screener import Candidate

Signal = Literal["buy", "sell", "hold"]


@dataclass
class SignalResult:
    ticker: str
    signal: Signal
    score: float
    reasons: list[str]


def score_candidate(candidate: Candidate, rsi_oversold: float, rsi_overbought: float) -> SignalResult:
    last = candidate.indicators.iloc[-1]
    score = 0.0
    reasons = []

    if last["rsi_14"] <= rsi_oversold:
        score += 1
        reasons.append(f"RSI {last['rsi_14']:.1f} oversold")
    elif last["rsi_14"] >= rsi_overbought:
        score -= 1
        reasons.append(f"RSI {last['rsi_14']:.1f} overbought")

    if last["macd_diff"] > 0:
        score += 1
        reasons.append("MACD above signal line")
    else:
        score -= 1
        reasons.append("MACD below signal line")

    if last["close"] > last["sma_50"]:
        score += 1
        reasons.append("price above SMA-50 (uptrend)")
    else:
        score -= 1
        reasons.append("price below SMA-50 (downtrend)")

    if candidate.momentum_63d > 0:
        score += 1
        reasons.append(f"positive 63d momentum ({candidate.momentum_63d:.1%})")
    else:
        reasons.append(f"negative 63d momentum ({candidate.momentum_63d:.1%})")

    if score >= 2:
        signal: Signal = "buy"
    elif score <= -2:
        signal = "sell"
    else:
        signal = "hold"

    return SignalResult(ticker=candidate.ticker, signal=signal, score=score, reasons=reasons)


def score_all(candidates: list[Candidate], rsi_oversold: float, rsi_overbought: float) -> list[SignalResult]:
    return [score_candidate(c, rsi_oversold, rsi_overbought) for c in candidates]
