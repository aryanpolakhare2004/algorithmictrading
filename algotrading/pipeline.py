"""Orchestrates the full flow: capital -> fetch -> screen -> signal -> allocate ->
backtest -> forecast -> (optional) paper-trade advance -> report.
"""

from dataclasses import dataclass

from .analysis.indicators import add_indicators
from .analysis.screener import Candidate, build_candidates
from .backtest.engine import run_backtest
from .backtest.metrics import Metrics
from .backtest.portfolio import Portfolio
from .data.fetch import get_universe_history
from .models import ml_signals
from .models.allocation import Allocation, allocate
from .models.forecast import Forecast, forecast_all
from .models.portfolio_optimizer import compute_returns, optimize_weights
from .models.signals import SignalResult, score_all
from .papertrade import state as paper_state
from .papertrade.engine import advance_day
from .strategies.buy_and_hold import run_buy_and_hold_backtest
from .strategies.mean_reversion import run_mean_reversion_backtest
from .strategies.momentum_rotation import run_momentum_rotation_backtest
from .strategies.sma_crossover import run_sma_crossover_backtest

STRATEGY_NAMES = ["rule_ml", "sma", "buy_hold", "momentum", "mean_reversion"]
STRATEGY_LABELS = {
    "rule_ml": "Rule+ML Strategy",
    "sma": "SMA Crossover",
    "buy_hold": "Buy & Hold",
    "momentum": "Momentum Rotation",
    "mean_reversion": "Mean Reversion",
}


@dataclass
class ComparisonResult:
    metrics: dict[str, Metrics]
    equity_curves: dict[str, list[float]]


@dataclass
class PipelineResult:
    candidates: list[Candidate]
    signals: list[SignalResult]
    allocation: Allocation
    backtest_metrics: Metrics
    backtest_equity_curve: list[float]
    forecasts: dict[str, Forecast]
    paper_portfolio: Portfolio | None
    ml_model_loaded: bool


def train_ml_model(settings: dict, tickers: list[str]) -> ml_signals.EvaluationReport:
    """Fetches history, builds the chronological train/test split, trains the
    ML direction classifier, saves it, and returns the evaluation diagnostics."""
    universe = tickers or settings["default_universe"]

    history = get_universe_history(
        universe, settings["history_period"], settings["history_interval"], settings["cache_dir"]
    )
    indicator_frames = {ticker: add_indicators(df) for ticker, df in history.items() if len(df) >= 60}

    horizon_days = settings["forecast_horizon_days"]
    train_frames, test_frames = ml_signals.chronological_split(
        indicator_frames, horizon_days=horizon_days, test_frac=settings["ml_test_frac"]
    )

    x_train, y_train = ml_signals.build_dataset(train_frames, horizon_days)
    x_test, y_test = ml_signals.build_dataset(test_frames, horizon_days)

    if x_train.empty or x_test.empty:
        raise ValueError("Not enough history to build a train/test split - widen the universe or history_period.")

    model = ml_signals.train_model(x_train, y_train)
    report = ml_signals.evaluate(model, x_train, y_train, x_test, y_test)

    ml_signals.save_model(
        settings["ml_model_path"],
        model,
        metadata={
            "universe": universe,
            "horizon_days": horizon_days,
            "train_rows": len(x_train),
            "test_rows": len(x_test),
        },
    )

    return report


def run_strategy_comparison(
    settings: dict, capital: float, tickers: list[str], strategy_names: list[str] | None = None
) -> ComparisonResult:
    """Backtests each requested strategy over the same universe/capital/history
    for a direct side-by-side comparison. Defaults to all strategies."""
    strategy_names = strategy_names or STRATEGY_NAMES
    universe = tickers or settings["default_universe"]
    risk_settings = settings["risk"]
    strategy_settings = settings["strategies"]

    history = get_universe_history(
        universe, settings["history_period"], settings["history_interval"], settings["cache_dir"]
    )
    indicator_frames = {ticker: add_indicators(df) for ticker, df in history.items() if len(df) >= 60}
    lookback_days = settings["backtest_lookback_days"]

    metrics = {}
    equity_curves = {}

    for name in strategy_names:
        if name == "rule_ml":
            pipeline_result = run_pipeline(settings, capital=capital, tickers=tickers, advance_paper_day=False)
            m, curve = pipeline_result.backtest_metrics, pipeline_result.backtest_equity_curve
        elif name == "sma":
            m, curve = run_sma_crossover_backtest(
                indicator_frames, capital=capital, lookback_days=lookback_days, **risk_settings
            )
        elif name == "buy_hold":
            m, curve = run_buy_and_hold_backtest(indicator_frames, capital=capital, lookback_days=lookback_days)
        elif name == "momentum":
            m, curve = run_momentum_rotation_backtest(
                indicator_frames,
                capital=capital,
                lookback_days=lookback_days,
                top_n=strategy_settings["momentum_top_n"],
                rebalance_days=strategy_settings["momentum_rebalance_days"],
                **risk_settings,
            )
        elif name == "mean_reversion":
            m, curve = run_mean_reversion_backtest(
                indicator_frames,
                capital=capital,
                lookback_days=lookback_days,
                rsi_buy=strategy_settings["mean_reversion_rsi_buy"],
                rsi_sell=strategy_settings["mean_reversion_rsi_sell"],
                **risk_settings,
            )
        else:
            raise ValueError(f"Unknown strategy: {name!r} (choose from {STRATEGY_NAMES})")

        metrics[name] = m
        equity_curves[name] = curve

    return ComparisonResult(metrics=metrics, equity_curves=equity_curves)


def run_pipeline(settings: dict, capital: float, tickers: list[str], advance_paper_day: bool) -> PipelineResult:
    universe = tickers or settings["default_universe"]
    risk_settings = settings["risk"]

    history = get_universe_history(
        universe, settings["history_period"], settings["history_interval"], settings["cache_dir"]
    )
    indicator_frames = {ticker: add_indicators(df) for ticker, df in history.items() if len(df) >= 60}

    min_avg_dollar_volume = settings["screener"]["min_avg_dollar_volume"]
    max_candidates = settings["screener"]["max_candidates"]

    candidates = build_candidates(
        indicator_frames,
        capital=capital,
        min_avg_dollar_volume=min_avg_dollar_volume,
        max_candidates=max_candidates,
    )

    rsi_oversold = settings["signals"]["rsi_oversold"]
    rsi_overbought = settings["signals"]["rsi_overbought"]

    ml_bundle = ml_signals.load_model(settings["ml_model_path"])

    signals = score_all(candidates, rsi_oversold, rsi_overbought, ml_bundle)

    prices = {c.ticker: c.last_close for c in candidates}

    buy_tickers = [s.ticker for s in signals if s.signal == "buy"]
    weights = None
    if len(buy_tickers) >= 2:
        candidates_by_ticker = {c.ticker: c for c in candidates}
        buy_returns = compute_returns(
            {ticker: candidates_by_ticker[ticker].indicators["close"] for ticker in buy_tickers},
            settings["optimization_lookback_days"],
        )
        weights = optimize_weights(buy_returns, settings["max_weight_per_position"]) or None

    allocation = allocate(signals, prices, capital, weights=weights)

    backtest_metrics, equity_curve = run_backtest(
        indicator_frames,
        capital=capital,
        lookback_days=settings["backtest_lookback_days"],
        min_avg_dollar_volume=min_avg_dollar_volume,
        max_candidates=max_candidates,
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
        ml_bundle=ml_bundle,
        optimization_lookback_days=settings["optimization_lookback_days"],
        max_weight_per_position=settings["max_weight_per_position"],
        **risk_settings,
    )

    closes = {c.ticker: c.indicators["close"] for c in candidates}
    forecasts = forecast_all(closes, settings["forecast_horizon_days"])

    paper_portfolio = None
    if advance_paper_day:
        paper_portfolio = paper_state.load_or_init(settings["paper_state_path"], capital)
        paper_portfolio = advance_day(
            paper_portfolio,
            candidates,
            rsi_oversold,
            rsi_overbought,
            ml_bundle,
            optimization_lookback_days=settings["optimization_lookback_days"],
            max_weight_per_position=settings["max_weight_per_position"],
            **risk_settings,
        )
        paper_state.save(settings["paper_state_path"], paper_portfolio)

    return PipelineResult(
        candidates=candidates,
        signals=signals,
        allocation=allocation,
        backtest_metrics=backtest_metrics,
        backtest_equity_curve=equity_curve,
        forecasts=forecasts,
        paper_portfolio=paper_portfolio,
        ml_model_loaded=ml_bundle is not None,
    )
