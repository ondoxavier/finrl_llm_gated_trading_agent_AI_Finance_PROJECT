#!/usr/bin/env python3
"""Inspect volatility and RSI distributions in the test dataset."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from src.config import CFG
from src.data_loader import download_ohlcv
from src.feature_engineering import add_features, make_feature_matrices


def main():
    all_tickers = CFG.tickers + [CFG.benchmark]
    raw_path = CFG.data_raw_dir / "ohlcv_all.csv"
    raw = download_ohlcv(all_tickers, CFG.start_date, CFG.end_date, raw_path)
    features_all = add_features(raw)
    stock_data = features_all[features_all["Ticker"].isin(CFG.tickers)].copy()
    prices, features = make_feature_matrices(stock_data)

    test_mask = prices.index >= pd.to_datetime(CFG.test_start_date)
    test_features = features.loc[test_mask]

    vol_cols = [c for c in test_features.columns if c.endswith("_volatility_20d")]
    rsi_cols = [c for c in test_features.columns if c.endswith("_rsi_14")]

    print("Volatility share by threshold:")
    for thr in [0.035, 0.045, 0.06, 0.07, 0.08, 0.09, 0.10]:
        any_vol = (test_features[vol_cols] >= thr).any(axis=1).mean()
        print(f"  vol >= {thr}: {any_vol:.1%}")

    print("\nRSI share high by threshold:")
    for thr in [75, 80, 85, 90]:
        any_high = (test_features[rsi_cols] >= thr).any(axis=1).mean()
        print(f"  rsi >= {thr}: {any_high:.1%}")

    print("\nRSI share low by threshold:")
    for thr in [25, 20, 15, 10]:
        any_low = (test_features[rsi_cols] <= thr).any(axis=1).mean()
        print(f"  rsi <= {thr}: {any_low:.1%}")

    print("\nJoint vol or RSI high share:")
    for vt in [0.045, 0.06, 0.08, 0.1]:
        for rsi in [75, 80, 85, 90]:
            vol_flag = (test_features[vol_cols] >= vt).any(axis=1)
            rsi_flag = (test_features[rsi_cols] >= rsi).any(axis=1)
            both = (vol_flag | rsi_flag).mean()
            print(f"  vol{vt} or rsi{rsi}: {both:.1%}")


if __name__ == "__main__":
    main()
