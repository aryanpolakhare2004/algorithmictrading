"""Persists the paper-trading portfolio to a JSON file so it accumulates across runs."""

import json
from pathlib import Path

from ..backtest.portfolio import Portfolio


def load_or_init(state_path: str, capital: float) -> Portfolio:
    path = Path(state_path)
    if not path.exists():
        return Portfolio(cash=capital)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return Portfolio(
        cash=data["cash"],
        positions=data["positions"],
        equity_curve=data["equity_curve"],
        cost_basis=data.get("cost_basis", {}),
        peak_equity=data.get("peak_equity"),
    )


def save(state_path: str, portfolio: Portfolio) -> None:
    path = Path(state_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "cash": portfolio.cash,
        "positions": portfolio.positions,
        "equity_curve": portfolio.equity_curve,
        "cost_basis": portfolio.cost_basis,
        "peak_equity": portfolio.peak_equity,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
