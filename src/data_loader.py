from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf


def download_ohlcv(
    tickers: Iterable[str],
    start: str,
    end: str,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """
    Download adjusted OHLCV data from Yahoo Finance.

    Output format:
    Date, Ticker, Open, High, Low, Close, Adj Close, Volume
    """
    tickers = list(tickers)

    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        group_by="ticker",
        progress=False,
        threads=True,
    )

    frames = []
    for ticker in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            df_t = raw[ticker].copy()
        else:
            df_t = raw.copy()

        df_t = df_t.reset_index()
        df_t["Ticker"] = ticker
        frames.append(df_t)

    data = pd.concat(frames, ignore_index=True)
    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(["Date", "Ticker"]).reset_index(drop=True)

    for ticker in tickers:
        ticker_data = data[data["Ticker"] == ticker]
        if ticker_data.empty or ticker_data["Close"].isna().all():
            raise RuntimeError(f"Download failed for {ticker}. yfinance returned no data or all NaNs.")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, index=False)

    return data


def load_ohlcv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.sort_values(["Date", "Ticker"]).reset_index(drop=True)


def pivot_close(data: pd.DataFrame, price_col: str = "Adj Close") -> pd.DataFrame:
    return data.pivot(index="Date", columns="Ticker", values=price_col).sort_index()
