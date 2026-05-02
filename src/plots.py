from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(histories: dict[str, pd.DataFrame], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))

    for name, hist in histories.items():
        df = hist.copy()
        df["date"] = pd.to_datetime(df["date"])
        normalized = df["portfolio_value"] / df["portfolio_value"].iloc[0]
        plt.plot(df["date"], normalized, label=name)

    plt.title("Normalized Portfolio Value")
    plt.xlabel("Date")
    plt.ylabel("Growth of $1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_drawdowns(histories: dict[str, pd.DataFrame], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))

    for name, hist in histories.items():
        df = hist.copy()
        df["date"] = pd.to_datetime(df["date"])
        values = df["portfolio_value"]
        drawdown = values / values.cummax() - 1.0
        plt.plot(df["date"], drawdown, label=name)

    plt.title("Portfolio Drawdown")
    plt.xlabel("Date")
    plt.ylabel("Drawdown")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_metric_bar(metrics_df: pd.DataFrame, metric: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 5))
    metrics_df[metric].plot(kind="bar")
    plt.title(metric.replace("_", " ").title())
    plt.ylabel(metric)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
