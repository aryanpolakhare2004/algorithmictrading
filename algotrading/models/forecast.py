"""Short-horizon price forecasting via ARIMA (statsmodels).

Kept simple and per-ticker: fits ARIMA(5,1,0) on closing prices and forecasts
forward `horizon_days`. This is a baseline seam — swappable later for an
LSTM or other sequence model without touching callers (same input/output shape).
"""

import logging
import warnings
from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

logger = logging.getLogger(__name__)


@dataclass
class Forecast:
    ticker: str
    last_close: float
    forecast_prices: list[float]
    expected_return: float


def forecast_ticker(ticker: str, close: pd.Series, horizon_days: int) -> Forecast | None:
    if len(close) < 100:
        logger.warning("Not enough history to forecast %s", ticker)
        return None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(close.values, order=(5, 1, 0))
            fitted = model.fit()
            preds = fitted.forecast(steps=horizon_days)
    except Exception:
        logger.warning("ARIMA forecast failed for %s", ticker, exc_info=True)
        return None

    last_close = float(close.iloc[-1])
    forecast_prices = [float(p) for p in preds]
    expected_return = (forecast_prices[-1] / last_close) - 1

    return Forecast(
        ticker=ticker,
        last_close=last_close,
        forecast_prices=forecast_prices,
        expected_return=expected_return,
    )


def forecast_all(closes: dict[str, pd.Series], horizon_days: int) -> dict[str, Forecast]:
    results = {}
    for ticker, close in closes.items():
        f = forecast_ticker(ticker, close, horizon_days)
        if f is not None:
            results[ticker] = f
    return results
