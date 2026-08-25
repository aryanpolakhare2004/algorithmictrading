from algotrading.backtest.metrics import compute_metrics


def test_flat_equity_curve_has_zero_return_and_drawdown():
    m = compute_metrics([10000.0] * 30)
    assert m.total_return == 0.0
    assert m.max_drawdown == 0.0
    assert m.sharpe == 0.0


def test_steadily_rising_equity_curve_has_positive_metrics():
    curve = [10000.0 * (1.001 ** i) for i in range(252)]
    m = compute_metrics(curve)
    assert m.total_return > 0
    assert m.cagr > 0
    assert m.max_drawdown == 0.0
    assert m.win_rate == 1.0


def test_drawdown_detected_after_a_drop():
    curve = [100.0, 110.0, 90.0, 95.0]
    m = compute_metrics(curve)
    assert m.max_drawdown < 0
    assert abs(m.max_drawdown - (90.0 / 110.0 - 1)) < 1e-9


def test_single_point_curve_returns_zeros():
    m = compute_metrics([10000.0])
    assert m.total_return == 0.0
    assert m.cagr == 0.0
    assert m.sharpe == 0.0
