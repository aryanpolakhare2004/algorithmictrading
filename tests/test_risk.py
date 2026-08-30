from algotrading.backtest.portfolio import Portfolio
from algotrading.risk import capped_budget, drawdown_breached, stop_loss_triggered


def test_stop_loss_triggered_below_threshold():
    assert stop_loss_triggered(cost_basis=100.0, current_price=89.0, stop_loss_pct=0.10) is True


def test_stop_loss_not_triggered_above_threshold():
    assert stop_loss_triggered(cost_basis=100.0, current_price=91.0, stop_loss_pct=0.10) is False


def test_stop_loss_triggered_exactly_at_threshold():
    assert stop_loss_triggered(cost_basis=100.0, current_price=90.0, stop_loss_pct=0.10) is True


def test_stop_loss_never_triggers_without_known_cost_basis():
    assert stop_loss_triggered(cost_basis=None, current_price=1.0, stop_loss_pct=0.10) is False


def test_drawdown_not_breached_at_peak():
    portfolio = Portfolio(cash=10000.0)
    portfolio.record_equity({})  # equity == cash == peak_equity
    assert drawdown_breached(portfolio, {}, max_drawdown_pct=0.25) is False


def test_drawdown_breached_after_large_drop():
    portfolio = Portfolio(cash=0.0, positions={"AAA": 100}, peak_equity=20000.0)
    prices = {"AAA": 50.0}  # equity now 0 cash + 5000 holdings = 5000, 75% below peak
    assert drawdown_breached(portfolio, prices, max_drawdown_pct=0.25) is True


def test_drawdown_not_breached_within_tolerance():
    portfolio = Portfolio(cash=9000.0, peak_equity=10000.0)
    assert drawdown_breached(portfolio, {}, max_drawdown_pct=0.25) is False


def test_capped_budget_limits_to_max_position_pct():
    assert capped_budget(desired_budget=8000.0, current_equity=10000.0, max_position_pct=0.30) == 3000.0


def test_capped_budget_passes_through_when_under_cap():
    assert capped_budget(desired_budget=1000.0, current_equity=10000.0, max_position_pct=0.30) == 1000.0
