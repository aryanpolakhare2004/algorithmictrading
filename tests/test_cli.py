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


def test_train_command_dispatches_with_parsed_tickers(monkeypatch):
    captured = {}

    fake_report = types.SimpleNamespace(
        train_accuracy=0.6,
        test_accuracy=0.55,
        baseline_accuracy=0.5,
        balanced_accuracy=0.55,
        train_test_gap=0.05,
        confusion=[[10, 5], [4, 11]],
        precision_recall_f1=([0.6, 0.6], [0.6, 0.6], [0.6, 0.6], [15, 15]),
    )

    def fake_train_ml_model(settings, tickers):
        captured["tickers"] = tickers
        return fake_report

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "train_ml_model", fake_train_ml_model)

    cli.main(["train", "--tickers", "aapl,msft"])

    assert captured["tickers"] == ["AAPL", "MSFT"]


def test_simulate_sma_dispatches_with_parsed_tickers_and_capital(monkeypatch):
    captured = {}

    def _metrics(total_return):
        return types.SimpleNamespace(
            total_return=total_return, cagr=total_return, sharpe=1.0, max_drawdown=-0.1, win_rate=0.5
        )

    fake_comparison = types.SimpleNamespace(
        sma_metrics=_metrics(0.1),
        sma_equity_curve=[10000, 11000],
        strategy_metrics=_metrics(0.2),
        strategy_equity_curve=[10000, 12000],
    )

    def fake_run_sma_comparison(settings, capital, tickers):
        captured["capital"] = capital
        captured["tickers"] = tickers
        return fake_comparison

    monkeypatch.setattr(cli, "load_settings", _fake_settings)
    monkeypatch.setattr(cli, "run_sma_comparison", fake_run_sma_comparison)
    monkeypatch.setattr(cli, "print_sma_comparison", lambda comparison: None)
    monkeypatch.setattr(cli, "save_sma_comparison_chart", lambda comparison, report_dir: "reports/sma_comparison.png")

    cli.main(["simulate-sma", "--capital", "2000", "--tickers", "aapl,ko"])

    assert captured["capital"] == 2000.0
    assert captured["tickers"] == ["AAPL", "KO"]


def test_simulate_sma_rejects_non_positive_capital(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_settings", _fake_settings)

    with pytest.raises(SystemExit):
        cli.main(["simulate-sma", "--capital", "0"])

    assert "must be positive" in capsys.readouterr().err


def test_train_report_warns_when_below_baseline_and_overfit(capsys):
    report = types.SimpleNamespace(
        train_accuracy=0.9,
        test_accuracy=0.5,
        baseline_accuracy=0.55,
        balanced_accuracy=0.5,
        train_test_gap=0.4,
        confusion=[[10, 5], [4, 11]],
        precision_recall_f1=([0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [15, 15]),
    )

    cli._print_training_report(report)

    out = capsys.readouterr().out
    assert "below the majority-class baseline" in out
    assert "overfitting" in out
