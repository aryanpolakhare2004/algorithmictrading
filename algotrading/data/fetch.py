"""Wraps yfinance for historical OHLCV and basic fundamentals, with local caching."""

import logging

import pandas as pd
import yfinance as yf

from . import cache

logger = logging.getLogger(__name__)


def get_history(ticker: str, period: str, interval: str, cache_dir: str) -> pd.DataFrame:
    cached = cache.load(cache_dir, ticker, period, interval)
    if cached is not None and not cached.empty:
        return cached

    df = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    if df.empty:
        logger.warning("No data returned for %s", ticker)
        return df

    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    cache.save(cache_dir, ticker, period, interval, df)
    return df


def get_fundamentals(ticker: str) -> dict:
    """Best-effort fundamentals snapshot; yfinance .info can be sparse/slow, so failures are non-fatal."""
    try:
        info = yf.Ticker(ticker).info
    except Exception:
        logger.warning("Failed to fetch fundamentals for %s", ticker, exc_info=True)
        return {}

    return {
        "sector": info.get("sector"),
        "market_cap": info.get("marketCap"),
        "pe_ratio": info.get("trailingPE"),
        "dividend_yield": info.get("dividendYield"),
    }


def get_universe_history(
    tickers: list[str], period: str, interval: str, cache_dir: str
) -> dict[str, pd.DataFrame]:
    result = {}
    for ticker in tickers:
        df = get_history(ticker, period, interval, cache_dir)
        if not df.empty:
            result[ticker] = df
    return result
