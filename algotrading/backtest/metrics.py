"""Standard backtest performance metrics computed from an equity curve."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Metrics:
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float
    win_rate: float


def compute_metrics(equity_curve: list[float], trading_days_per_year: int = 252) -> Metrics:
    equity = np.array(equity_curve, dtype=float)
    if len(equity) < 2:
        return Metrics(total_return=0.0, cagr=0.0, sharpe=0.0, max_drawdown=0.0, win_rate=0.0)

    daily_returns = equity[1:] / equity[:-1] - 1

    total_return = equity[-1] / equity[0] - 1
    years = len(equity) / trading_days_per_year
    cagr = (equity[-1] / equity[0]) ** (1 / years) - 1 if years > 0 and equity[0] > 0 else 0.0

    if daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(trading_days_per_year)
    else:
        sharpe = 0.0

    running_max = np.maximum.accumulate(equity)
    drawdowns = (equity - running_max) / running_max
    max_drawdown = float(drawdowns.min())

    win_rate = float((daily_returns > 0).mean())

    return Metrics(
        total_return=float(total_return),
        cagr=float(cagr),
        sharpe=float(sharpe),
        max_drawdown=max_drawdown,
        win_rate=win_rate,
    )
