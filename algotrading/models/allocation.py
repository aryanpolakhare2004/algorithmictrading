"""Turns buy signals into whole-share position sizes that fit within the given capital.

Default strategy: equal-weight split of capital across all "buy" signals. An
optional `weights` dict (from models/portfolio_optimizer.py) overrides this
with mean-variance-optimized weights instead. Either way, budgets are rounded
down to whole shares (no fractional-share trading assumed), leftover kept as cash.
"""

from dataclasses import dataclass

from .signals import SignalResult


@dataclass
class Position:
    ticker: str
    shares: int
    price: float
    cost: float


@dataclass
class Allocation:
    positions: list[Position]
    cash_remaining: float
    capital: float


def allocate(
    signals: list[SignalResult],
    prices: dict[str, float],
    capital: float,
    weights: dict[str, float] | None = None,
) -> Allocation:
    buys = [s for s in signals if s.signal == "buy"]

    if not buys:
        return Allocation(positions=[], cash_remaining=capital, capital=capital)

    if weights is None:
        weights = {s.ticker: 1.0 / len(buys) for s in buys}

    positions = []
    cash = capital

    for s in buys:
        price = prices[s.ticker]
        budget = capital * weights.get(s.ticker, 0.0)
        shares = int(budget // price)
        if shares <= 0:
            continue
        cost = shares * price
        positions.append(Position(ticker=s.ticker, shares=shares, price=price, cost=cost))
        cash -= cost

    return Allocation(positions=positions, cash_remaining=cash, capital=capital)
