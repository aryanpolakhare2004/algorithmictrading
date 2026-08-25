"""Local on-disk cache for historical OHLCV data, keyed by ticker/period/interval.

Avoids re-hitting yfinance on every run within the same trading day.
"""

from datetime import date
from pathlib import Path

import pandas as pd


def _cache_path(cache_dir: str, ticker: str, period: str, interval: str) -> Path:
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ticker}_{period}_{interval}_{date.today().isoformat()}.parquet"


def load(cache_dir: str, ticker: str, period: str, interval: str) -> pd.DataFrame | None:
    path = _cache_path(cache_dir, ticker, period, interval)
    if path.exists():
        return pd.read_parquet(path)
    return None


def save(cache_dir: str, ticker: str, period: str, interval: str, df: pd.DataFrame) -> None:
    path = _cache_path(cache_dir, ticker, period, interval)
    df.to_parquet(path)
