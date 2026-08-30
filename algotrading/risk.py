"""Shared risk-control checks used by every engine/strategy that trades a
Portfolio: a per-position stop-loss, a max-drawdown circuit breaker that
pauses new buying (existing positions are still managed normally), and a
per-position budget cap. Kept as pure functions in one place so the same
rules apply consistently everywhere instead of being re-implemented per engine.
"""

from .backtest.portfolio import Portfolio


def stop_loss_triggered(cost_basis: float | None, current_price: float, stop_loss_pct: float) -> bool:
    """True if current_price has fallen more than stop_loss_pct below cost_basis.
    cost_basis=None (entry price unknown) never triggers - can't evaluate without it."""
    if cost_basis is None or cost_basis <= 0:
        return False
    return current_price <= cost_basis * (1 - stop_loss_pct)


def drawdown_breached(portfolio: Portfolio, prices: dict[str, float], max_drawdown_pct: float) -> bool:
    """True if current equity is more than max_drawdown_pct below the portfolio's
    peak equity. Stateless per call - automatically re-arms once equity recovers."""
    if portfolio.peak_equity is None or portfolio.peak_equity <= 0:
        return False
    equity = portfolio.market_value(prices)
    drawdown = (equity - portfolio.peak_equity) / portfolio.peak_equity
    return drawdown <= -max_drawdown_pct


def capped_budget(desired_budget: float, current_equity: float, max_position_pct: float) -> float:
    """Caps a position's budget to max_position_pct of current total equity."""
    return min(desired_budget, current_equity * max_position_pct)
