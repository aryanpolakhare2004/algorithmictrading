import types

from algotrading.report import print_strategy_comparison


def _metrics(total_return, cagr=0.0, sharpe=0.0, max_drawdown=0.0, win_rate=0.0):
    return types.SimpleNamespace(
        total_return=total_return, cagr=cagr, sharpe=sharpe, max_drawdown=max_drawdown, win_rate=win_rate
    )


def _comparison(**returns_by_name):
    metrics = {name: _metrics(total_return) for name, total_return in returns_by_name.items()}
    equity_curves = {name: [10000] for name in returns_by_name}
    return types.SimpleNamespace(metrics=metrics, equity_curves=equity_curves)


def test_print_strategy_comparison_reports_best_by_label(capsys):
    print_strategy_comparison(_comparison(sma=0.2, rule_ml=0.1))
    out = capsys.readouterr().out
    assert "Best total return" in out
    assert "SMA Crossover" in out


def test_print_strategy_comparison_switches_best_performer(capsys):
    print_strategy_comparison(_comparison(sma=0.05, rule_ml=0.3))
    out = capsys.readouterr().out
    assert "Rule+ML Strategy" in out


def test_print_strategy_comparison_handles_many_strategies(capsys):
    print_strategy_comparison(_comparison(sma=0.1, rule_ml=0.2, buy_hold=0.05, momentum=0.15, mean_reversion=0.02))
    out = capsys.readouterr().out
    assert "Best total return" in out
    assert "Rule+ML Strategy" in out
