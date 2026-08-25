"""Thin wrapper around data.fetch.get_fundamentals for use by the screener."""

from ..data import fetch


def fundamentals_for(tickers: list[str]) -> dict[str, dict]:
    return {ticker: fetch.get_fundamentals(ticker) for ticker in tickers}
