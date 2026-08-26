"""Technical indicators computed with the pure-python `ta` package (no ta-lib C build needed)."""

import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD, SMAIndicator
from ta.volatility import AverageTrueRange, BollingerBands


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy of df with indicator columns appended."""
    out = df.copy()
    close = out["close"]

    out["sma_20"] = SMAIndicator(close, window=20).sma_indicator()
    out["sma_50"] = SMAIndicator(close, window=50).sma_indicator()
    out["ema_12"] = EMAIndicator(close, window=12).ema_indicator()
    out["ema_26"] = EMAIndicator(close, window=26).ema_indicator()

    macd = MACD(close)
    out["macd"] = macd.macd()
    out["macd_signal"] = macd.macd_signal()
    out["macd_diff"] = macd.macd_diff()

    out["rsi_14"] = RSIIndicator(close, window=14).rsi()

    bb = BollingerBands(close, window=20, window_dev=2)
    out["bb_high"] = bb.bollinger_hband()
    out["bb_low"] = bb.bollinger_lband()

    out["atr_14"] = AverageTrueRange(
        out["high"], out["low"], close, window=14
    ).average_true_range()

    out["avg_dollar_volume_20"] = (close * out["volume"]).rolling(20).mean()
    out["momentum_63d"] = close / close.shift(63) - 1

    return out
