"""Flattens a PipelineResult into a plain, JSON-serializable dict.

Used by both the JSON API and the HTML templates so the two surfaces stay
in sync from a single source of truth.
"""

from ..pipeline import PipelineResult


def result_to_dict(result: PipelineResult, capital: float) -> dict:
    signal_by_ticker = {s.ticker: s for s in result.signals}

    candidates = []
    for c in result.candidates:
        s = signal_by_ticker[c.ticker]
        candidates.append(
            {
                "ticker": c.ticker,
                "price": c.last_close,
                "signal": s.signal,
                "rule_signal": s.rule_signal,
                "ml_direction": s.ml_direction,
                "ml_confidence": s.ml_confidence,
                "score": s.score,
                "reasons": s.reasons,
                "rsi_14": c.rsi_14,
                "momentum_63d": c.momentum_63d,
            }
        )

    allocation = {
        "positions": [
            {
                "ticker": p.ticker,
                "shares": p.shares,
                "price": p.price,
                "cost": p.cost,
                "weight": p.cost / result.allocation.capital,
            }
            for p in result.allocation.positions
        ],
        "cash_remaining": result.allocation.cash_remaining,
        "capital": result.allocation.capital,
    }

    m = result.backtest_metrics
    backtest = {
        "total_return": m.total_return,
        "cagr": m.cagr,
        "sharpe": m.sharpe,
        "max_drawdown": m.max_drawdown,
        "win_rate": m.win_rate,
        "equity_curve": result.backtest_equity_curve,
    }

    forecasts = {
        ticker: {
            "last_close": f.last_close,
            "forecast_prices": f.forecast_prices,
            "expected_return": f.expected_return,
        }
        for ticker, f in result.forecasts.items()
    }

    paper_portfolio = None
    if result.paper_portfolio is not None:
        pp = result.paper_portfolio
        paper_portfolio = {
            "cash": pp.cash,
            "positions": pp.positions,
            "equity_curve": pp.equity_curve,
        }

    return {
        "capital": capital,
        "candidates": candidates,
        "allocation": allocation,
        "backtest": backtest,
        "forecasts": forecasts,
        "paper_portfolio": paper_portfolio,
        "ml_model_loaded": result.ml_model_loaded,
    }
