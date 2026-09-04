import types

import pytest

from algotrading import cli


def _fake_settings():
    return {"report_dir": "reports", "ml_model_path": ".cache/ml_model.joblib"}


def test_build_parser_requires_capital_for_run():
    parser = cli.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["run"])


def test_run_rejects_non_positive_capital(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", _fake_settings)

    with pytest.raises(SystemExit):
        cli.main(["run", "--capital", "-5"])

    assert "must be positive" in capsys.readouterr().err


def test_run_parses_tickers_and_dispatches_to_pipeline(monkeypatch):
    captured = {}

    def fake_run_pipeline(settings, capital, tickers, advance_paper_day):
        captured["capital"] = capital
        captured["tickers"] = tickers
        captured["advance_paper_day"] = advance_paper_day
        return types.SimpleNamespace()

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(cli, "print_summary", lambda result, capital: None)
    monkeypatch.setattr(cli, "save_chart", lambda result, report_dir: "reports/run_summary.png")

    cli.main(["run", "--capital", "5000", "--tickers", "aapl, msft"])

    assert captured["capital"] == 5000.0
    assert captured["tickers"] == ["AAPL", "MSFT"]
    assert captured["advance_paper_day"] is False


def test_run_advance_day_flag_is_passed_through(monkeypatch):
    captured = {}

    def fake_run_pipeline(settings, capital, tickers, advance_paper_day):
        captured["advance_paper_day"] = advance_paper_day
        return types.SimpleNamespace()

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(cli, "print_summary", lambda result, capital: None)
    monkeypatch.setattr(cli, "save_chart", lambda result, report_dir: "reports/run_summary.png")

    cli.main(["run", "--capital", "1000", "--advance-day"])

    assert captured["advance_paper_day"] is True


def test_run_defaults_to_empty_tickers_when_not_provided(monkeypatch):
    captured = {}

    def fake_run_pipeline(settings, capital, tickers, advance_paper_day):
        captured["tickers"] = tickers
        return types.SimpleNamespace()

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(cli, "print_summary", lambda result, capital: None)
    monkeypatch.setattr(cli, "save_chart", lambda result, report_dir: "reports/run_summary.png")

    cli.main(["run", "--capital", "1000"])

    assert captured["tickers"] == []


def _fake_fold_report(train_accuracy=0.6, test_accuracy=0.55, baseline_accuracy=0.5, balanced_accuracy=0.55, train_test_gap=0.05):
    return types.SimpleNamespace(
        train_accuracy=train_accuracy,
        test_accuracy=test_accuracy,
        baseline_accuracy=baseline_accuracy,
        balanced_accuracy=balanced_accuracy,
        train_test_gap=train_test_gap,
        confusion=[[10, 5], [4, 11]],
        precision_recall_f1=([0.6, 0.6], [0.6, 0.6], [0.6, 0.6], [15, 15]),
    )


def _fake_walk_forward_report(fold_reports=None, mean_test_accuracy=0.55, std_test_accuracy=0.02, mean_baseline_accuracy=0.5, mean_balanced_accuracy=0.55, mean_train_test_gap=0.05):
    return types.SimpleNamespace(
        fold_reports=fold_reports if fold_reports is not None else [_fake_fold_report()],
        mean_test_accuracy=mean_test_accuracy,
        std_test_accuracy=std_test_accuracy,
        mean_baseline_accuracy=mean_baseline_accuracy,
        mean_balanced_accuracy=mean_balanced_accuracy,
        mean_train_test_gap=mean_train_test_gap,
    )


def test_train_command_dispatches_with_parsed_tickers(monkeypatch):
    captured = {}

    fake_report = _fake_walk_forward_report()

    def fake_train_ml_model(settings, tickers):
        captured["tickers"] = tickers
        return fake_report

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "train_ml_model", fake_train_ml_model)

    cli.main(["train", "--tickers", "aapl,msft"])

    assert captured["tickers"] == ["AAPL", "MSFT"]


def test_compare_strategies_dispatches_with_parsed_tickers_and_capital(monkeypatch):
    captured = {}

    def _metrics(total_return):
        return types.SimpleNamespace(
            total_return=total_return, cagr=total_return, sharpe=1.0, max_drawdown=-0.1, win_rate=0.5
        )

    fake_comparison = types.SimpleNamespace(
        metrics={"rule_ml": _metrics(0.2), "sma": _metrics(0.1)},
        equity_curves={"rule_ml": [10000, 12000], "sma": [10000, 11000]},
    )

    def fake_run_strategy_comparison(settings, capital, tickers, strategy_names):
        captured["capital"] = capital
        captured["tickers"] = tickers
        captured["strategy_names"] = strategy_names
        return fake_comparison

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_strategy_comparison", fake_run_strategy_comparison)
    monkeypatch.setattr(cli, "print_strategy_comparison", lambda comparison: None)
    monkeypatch.setattr(cli, "save_strategy_comparison_chart", lambda comparison, report_dir: "reports/strategy_comparison.png")

    cli.main(["compare-strategies", "--capital", "2000", "--tickers", "aapl,ko"])

    assert captured["capital"] == 2000.0
    assert captured["tickers"] == ["AAPL", "KO"]
    assert captured["strategy_names"] is None


def test_compare_strategies_parses_strategies_list(monkeypatch):
    captured = {}

    fake_comparison = types.SimpleNamespace(metrics={}, equity_curves={})

    def fake_run_strategy_comparison(settings, capital, tickers, strategy_names):
        captured["strategy_names"] = strategy_names
        return fake_comparison

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_strategy_comparison", fake_run_strategy_comparison)
    monkeypatch.setattr(cli, "print_strategy_comparison", lambda comparison: None)
    monkeypatch.setattr(cli, "save_strategy_comparison_chart", lambda comparison, report_dir: "reports/strategy_comparison.png")

    cli.main(["compare-strategies", "--capital", "2000", "--strategies", "sma,buy_hold"])

    assert captured["strategy_names"] == ["sma", "buy_hold"]


def test_compare_strategies_rejects_unknown_strategy_name(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", _fake_settings)

    with pytest.raises(SystemExit):
        cli.main(["compare-strategies", "--capital", "2000", "--strategies", "not_a_real_strategy"])

    assert "Unknown strategy name" in capsys.readouterr().err


def test_compare_strategies_rejects_non_positive_capital(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", _fake_settings)

    with pytest.raises(SystemExit):
        cli.main(["compare-strategies", "--capital", "0"])

    assert "must be positive" in capsys.readouterr().err


def test_train_report_warns_when_below_baseline_and_overfit(capsys):
    report = _fake_walk_forward_report(
        fold_reports=[_fake_fold_report(train_accuracy=0.9, test_accuracy=0.5, baseline_accuracy=0.55, train_test_gap=0.4)],
        mean_test_accuracy=0.5,
        mean_baseline_accuracy=0.55,
        mean_train_test_gap=0.4,
    )

    cli._print_training_report(report)

    out = capsys.readouterr().out
    assert "below the majority-class baseline" in out
    assert "overfitting" in out


def test_train_report_notes_high_variance_across_folds(capsys):
    report = _fake_walk_forward_report(
        fold_reports=[_fake_fold_report(test_accuracy=0.4), _fake_fold_report(test_accuracy=0.7)],
        std_test_accuracy=0.15,
    )

    cli._print_training_report(report)

    out = capsys.readouterr().out
    assert "varies notably across time windows" in out
