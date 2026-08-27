"""Rule-based buy/sell/hold signal scoring, optionally confirmed by an ML classifier.

Kept intentionally simple and transparent for the MVP: combines RSI extremes,
MACD crossover direction, trend vs SMA-50, and 63-day momentum into one score
per candidate. `_score_row` is the single source of truth for that formula -
`score_candidate` applies it to a Candidate's latest indicator row (for the
"today" report/allocation), and `score_row` applies it to an arbitrary
historical row (used by the backtest engine so backtested trades follow
exactly the same rule as the live signal, not a re-implementation of it).

When an `ml_signals.MLBundle` is available (see `models/ml_signals.py`), a
buy/sell only fires if the rule-based score AND the ML direction prediction
agree (`combine_with_ml`) - this is a confirmation filter, not a replacement,
and is meant to cut down on signals the two approaches disagree on. Without a
trained model, behavior is unchanged (pure rule-based).
"""

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from ..analysis.screener import Candidate
from . import ml_signals

Signal = Literal["buy", "sell", "hold"]


@dataclass
class SignalResult:
    ticker: str
    signal: Signal
    rule_signal: Signal
    ml_direction: str | None
    ml_confidence: float | None
    score: float
    reasons: list[str]


def _score_row(
    rsi_14: float,
    macd_diff: float,
    close: float,
    sma_50: float,
    momentum_63d: float,
    rsi_oversold: float,
    rsi_overbought: float,
) -> tuple[float, list[str]]:
    score = 0.0
    reasons = []

    if rsi_14 <= rsi_oversold:
        score += 1
        reasons.append(f"RSI {rsi_14:.1f} oversold")
    elif rsi_14 >= rsi_overbought:
        score -= 1
        reasons.append(f"RSI {rsi_14:.1f} overbought")

    if macd_diff > 0:
        score += 1
        reasons.append("MACD above signal line")
    else:
        score -= 1
        reasons.append("MACD below signal line")

    if close > sma_50:
        score += 1
        reasons.append("price above SMA-50 (uptrend)")
    else:
        score -= 1
        reasons.append("price below SMA-50 (downtrend)")

    if momentum_63d > 0:
        score += 1
        reasons.append(f"positive 63d momentum ({momentum_63d:.1%})")
    else:
        reasons.append(f"negative 63d momentum ({momentum_63d:.1%})")

    return score, reasons


def _signal_from_score(score: float) -> Signal:
    if score >= 2:
        return "buy"
    if score <= -2:
        return "sell"
    return "hold"


def combine_with_ml(rule_signal: Signal, ml_direction: str | None) -> Signal:
    """Requires the rule-based signal and the ML direction to agree before a
    buy/sell fires. ml_direction=None (no trained model, or insufficient
    history for this row) passes the rule signal through unchanged."""
    if ml_direction is None:
        return rule_signal
    if rule_signal == "buy" and ml_direction == "up":
        return "buy"
    if rule_signal == "sell" and ml_direction == "down":
        return "sell"
    return "hold"


def score_candidate(
    candidate: Candidate,
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
) -> SignalResult:
    last = candidate.indicators.iloc[-1]
    score, reasons = _score_row(
        rsi_14=last["rsi_14"],
        macd_diff=last["macd_diff"],
        close=last["close"],
        sma_50=last["sma_50"],
        momentum_63d=candidate.momentum_63d,
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
    )
    rule_signal = _signal_from_score(score)

    ml_direction, ml_confidence = (None, None)
    if ml_bundle is not None:
        ml_direction, ml_confidence = ml_signals.predict_direction(ml_bundle, last)

    return SignalResult(
        ticker=candidate.ticker,
        signal=combine_with_ml(rule_signal, ml_direction),
        rule_signal=rule_signal,
        ml_direction=ml_direction,
        ml_confidence=ml_confidence,
        score=score,
        reasons=reasons,
    )


def score_all(
    candidates: list[Candidate],
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
) -> list[SignalResult]:
    return [score_candidate(c, rsi_oversold, rsi_overbought, ml_bundle) for c in candidates]


def score_row(
    row: pd.Series,
    rsi_oversold: float,
    rsi_overbought: float,
    ml_bundle: ml_signals.MLBundle | None = None,
) -> tuple[Signal, float]:
    """Applies the same scoring formula as score_candidate to an arbitrary
    indicator row (e.g. a historical day from the backtest engine)."""
    score, _ = _score_row(
        rsi_14=row["rsi_14"],
        macd_diff=row["macd_diff"],
        close=row["close"],
        sma_50=row["sma_50"],
        momentum_63d=row["momentum_63d"],
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
    )
    rule_signal = _signal_from_score(score)

    ml_direction = None
    if ml_bundle is not None:
        ml_direction, _ = ml_signals.predict_direction(ml_bundle, row)

    return combine_with_ml(rule_signal, ml_direction), score
