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
from .models.allocation import Allocation, allocate
from .models.forecast import Forecast, forecast_all
from .models.signals import SignalResult, score_all
from .papertrade import state as paper_state
from .papertrade.engine import advance_day


@dataclass
class PipelineResult:
    candidates: list[Candidate]
    signals: list[SignalResult]
    allocation: Allocation
    backtest_metrics: Metrics
    backtest_equity_curve: list[float]
    forecasts: dict[str, Forecast]
    paper_portfolio: Portfolio | None


def run_pipeline(settings: dict, capital: float, tickers: list[str], advance_paper_day: bool) -> PipelineResult:
    universe = tickers or settings["default_universe"]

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

    signals = score_all(candidates, rsi_oversold, rsi_overbought)

    prices = {c.ticker: c.last_close for c in candidates}
    allocation = allocate(signals, prices, capital)

    backtest_metrics, equity_curve = run_backtest(
        indicator_frames,
        capital=capital,
        lookback_days=settings["backtest_lookback_days"],
        min_avg_dollar_volume=min_avg_dollar_volume,
        max_candidates=max_candidates,
        rsi_oversold=rsi_oversold,
        rsi_overbought=rsi_overbought,
    )

    closes = {c.ticker: c.indicators["close"] for c in candidates}
    forecasts = forecast_all(closes, settings["forecast_horizon_days"])

    paper_portfolio = None
    if advance_paper_day:
        paper_portfolio = paper_state.load_or_init(settings["paper_state_path"], capital)
        paper_portfolio = advance_day(paper_portfolio, candidates, rsi_oversold, rsi_overbought)
        paper_state.save(settings["paper_state_path"], paper_portfolio)

    return PipelineResult(
        candidates=candidates,
        signals=signals,
        allocation=allocation,
        backtest_metrics=backtest_metrics,
        backtest_equity_curve=equity_curve,
        forecasts=forecasts,
        paper_portfolio=paper_portfolio,
    )
