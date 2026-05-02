from __future__ import annotations

import numpy as np
import pandas as pd


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()

    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False).mean()
    macd_hist = macd - macd_signal

    return macd, macd_signal, macd_hist


def compute_cci(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 20) -> pd.Series:
    typical_price = (high + low + close) / 3
    sma = typical_price.rolling(window=window, min_periods=window).mean()
    mad = typical_price.rolling(window=window, min_periods=window).apply(
        lambda x: np.mean(np.abs(x - np.mean(x))), raw=True
    )
    return (typical_price - sma) / (0.015 * mad.replace(0, np.nan))


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(window=window, min_periods=window).mean()
    plus_di = 100 * plus_dm.rolling(window=window, min_periods=window).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.rolling(window=window, min_periods=window).mean() / atr.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(window=window, min_periods=window).mean()


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add point-in-time features for each ticker.

    Important:
    All indicators are computed using rolling or expanding operations that only depend
    on current and past observations. No future data is used.
    """
    required = {"Date", "Ticker", "Open", "High", "Low", "Close", "Adj Close", "Volume"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    frames = []

    for ticker, df_t in data.groupby("Ticker", sort=False):
        df_t = df_t.sort_values("Date").copy()

        close = df_t["Adj Close"].astype(float)
        high = df_t["High"].astype(float)
        low = df_t["Low"].astype(float)

        df_t["return_1d"] = close.pct_change()
        df_t["return_5d"] = close.pct_change(5)

        df_t["volatility_20d"] = df_t["return_1d"].rolling(20, min_periods=20).std()
        df_t["sma_20"] = close.rolling(20, min_periods=20).mean()
        df_t["sma_50"] = close.rolling(50, min_periods=50).mean()
        df_t["sma_gap_20_50"] = df_t["sma_20"] / df_t["sma_50"] - 1

        df_t["rsi_14"] = compute_rsi(close, 14)

        macd, macd_signal, macd_hist = compute_macd(close)
        df_t["macd"] = macd
        df_t["macd_signal"] = macd_signal
        df_t["macd_hist"] = macd_hist
        df_t["macd_hist_change"] = df_t["macd_hist"].diff()

        df_t["cci_20"] = compute_cci(high, low, close, 20)
        df_t["adx_14"] = compute_adx(high, low, close, 14)

        volume_mean = df_t["Volume"].rolling(20, min_periods=20).mean()
        volume_std = df_t["Volume"].rolling(20, min_periods=20).std()
        df_t["volume_zscore_20"] = (df_t["Volume"] - volume_mean) / volume_std.replace(0, np.nan)

        frames.append(df_t)

    out = pd.concat(frames, ignore_index=True)
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.sort_values(["Date", "Ticker"]).reset_index(drop=True)
    return out


def make_feature_matrices(
    data: pd.DataFrame,
    feature_cols: list[str] | None = None,
    price_col: str = "Adj Close",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if feature_cols is None:
        feature_cols = [
            "return_1d",
            "return_5d",
            "volatility_20d",
            "sma_gap_20_50",
            "rsi_14",
            "macd",
            "macd_signal",
            "macd_hist",
            "macd_hist_change",
            "cci_20",
            "adx_14",
            "volume_zscore_20",
        ]

    price_matrix = data.pivot(index="Date", columns="Ticker", values=price_col).sort_index()

    feature_frames = []
    for col in feature_cols:
        wide = data.pivot(index="Date", columns="Ticker", values=col).sort_index()
        wide.columns = [f"{ticker}_{col}" for ticker in wide.columns]
        feature_frames.append(wide)

    features = pd.concat(feature_frames, axis=1).sort_index()
    features = features.ffill().fillna(0.0)

    price_matrix = price_matrix.ffill().dropna()

    common_index = price_matrix.index.intersection(features.index)
    return price_matrix.loc[common_index], features.loc[common_index]
