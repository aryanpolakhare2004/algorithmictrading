import types

from algotrading.report import print_sma_comparison


def _metrics(total_return, cagr=0.0, sharpe=0.0, max_drawdown=0.0, win_rate=0.0):
    return types.SimpleNamespace(
        total_return=total_return, cagr=cagr, sharpe=sharpe, max_drawdown=max_drawdown, win_rate=win_rate
    )


def _comparison(sma_return, strategy_return):
    return types.SimpleNamespace(
        sma_metrics=_metrics(sma_return),
        sma_equity_curve=[10000],
        strategy_metrics=_metrics(strategy_return),
        strategy_equity_curve=[10000],
    )


def test_print_sma_comparison_reports_sma_outperformance(capsys):
    print_sma_comparison(_comparison(sma_return=0.2, strategy_return=0.1))
    out = capsys.readouterr().out
    assert "SMA crossover outperformed" in out


def test_print_sma_comparison_reports_strategy_outperformance(capsys):
    print_sma_comparison(_comparison(sma_return=0.05, strategy_return=0.3))
    out = capsys.readouterr().out
    assert "rule+ML strategy outperformed" in out
