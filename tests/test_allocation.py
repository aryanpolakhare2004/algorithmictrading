from algotrading.models.allocation import allocate
from algotrading.models.signals import SignalResult


def _signal(ticker, signal, score=2.0):
    return SignalResult(
        ticker=ticker, signal=signal, rule_signal=signal, ml_direction=None, ml_confidence=None,
        score=score, reasons=[],
    )


def test_no_buy_signals_leaves_capital_as_cash():
    signals = [_signal("AAPL", "sell"), _signal("MSFT", "hold")]
    alloc = allocate(signals, prices={"AAPL": 100, "MSFT": 200}, capital=10000)
    assert alloc.positions == []
    assert alloc.cash_remaining == 10000


def test_equal_weight_split_across_buys_within_capital():
    signals = [_signal("AAPL", "buy"), _signal("MSFT", "buy")]
    prices = {"AAPL": 100.0, "MSFT": 300.0}
    alloc = allocate(signals, prices, capital=10000)

    by_ticker = {p.ticker: p for p in alloc.positions}
    assert by_ticker["AAPL"].shares == 50  # 5000 budget / 100
    assert by_ticker["MSFT"].shares == 16  # 5000 budget / 300 -> floor

    total_cost = sum(p.cost for p in alloc.positions)
    assert alloc.cash_remaining == 10000 - total_cost
    assert alloc.cash_remaining >= 0


def test_unaffordable_ticker_gets_zero_shares_and_no_position():
    signals = [_signal("BRK.A", "buy")]
    alloc = allocate(signals, prices={"BRK.A": 500000.0}, capital=1000)
    assert alloc.positions == []
    assert alloc.cash_remaining == 1000


def test_explicit_weights_override_equal_split():
    signals = [_signal("AAPL", "buy"), _signal("MSFT", "buy")]
    prices = {"AAPL": 100.0, "MSFT": 100.0}
    weights = {"AAPL": 0.8, "MSFT": 0.2}

    alloc = allocate(signals, prices, capital=1000, weights=weights)

    by_ticker = {p.ticker: p for p in alloc.positions}
    assert by_ticker["AAPL"].shares == 8  # 800 budget / 100
    assert by_ticker["MSFT"].shares == 2  # 200 budget / 100
