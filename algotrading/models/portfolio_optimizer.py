"""Mean-variance (max Sharpe) portfolio optimization for sizing positions
across a set of buy-signal tickers, in place of a flat equal-weight split.

Used by pipeline.py (the live "Allocate" step), backtest/engine.py (applied
point-in-time so the backtest never sees future returns), and
papertrade/engine.py, so all three sizing paths behave the same way.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS_PER_YEAR = 252
MIN_RETURN_OBSERVATIONS = 20


def compute_returns(price_series: dict[str, pd.Series], lookback_days: int) -> pd.DataFrame:
    """Pools daily pct-change returns per ticker over the trailing lookback_days,
    aligned to a common date index. Tickers with too little history are dropped."""
    aligned = {}
    for ticker, close in price_series.items():
        tail = close.tail(lookback_days + 1)
        returns = tail.pct_change().dropna()
        if len(returns) < MIN_RETURN_OBSERVATIONS:
            continue
        aligned[ticker] = returns

    if not aligned:
        return pd.DataFrame()

    common_index = None
    for r in aligned.values():
        common_index = r.index if common_index is None else common_index.intersection(r.index)

    return pd.DataFrame({ticker: r.loc[common_index] for ticker, r in aligned.items()})


def optimize_weights(
    returns: pd.DataFrame,
    max_weight_per_position: float,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Maximizes annualized Sharpe ratio subject to weights summing to 1 and a
    per-position cap. Falls back to equal weight whenever there isn't enough
    data, the cap is infeasible, or the optimizer fails to converge."""
    tickers = list(returns.columns)
    n = len(tickers)

    if n == 0:
        return {}

    equal_weight = {t: 1.0 / n for t in tickers}
    if n < 2 or len(returns) < MIN_RETURN_OBSERVATIONS:
        return equal_weight

    cap = max_weight_per_position
    if n * cap < 1.0:
        cap = 1.0 / n  # cap too tight to reach full investment - relax evenly

    mean_returns = returns.mean().to_numpy() * TRADING_DAYS_PER_YEAR
    cov_matrix = returns.cov().to_numpy() * TRADING_DAYS_PER_YEAR

    def neg_sharpe(weights: np.ndarray) -> float:
        port_return = weights @ mean_returns
        port_vol = np.sqrt(weights @ cov_matrix @ weights)
        if port_vol <= 0:
            return 0.0
        return -(port_return - risk_free_rate) / port_vol

    bounds = [(0.0, cap)] * n
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    x0 = np.full(n, 1.0 / n)

    result = minimize(neg_sharpe, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if not result.success:
        return equal_weight

    weights = {ticker: max(float(w), 0.0) for ticker, w in zip(tickers, result.x)}
    total = sum(weights.values())
    if total <= 0:
        return equal_weight

    return {ticker: w / total for ticker, w in weights.items()}
