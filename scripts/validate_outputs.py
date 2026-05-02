from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import CFG


def main() -> None:
    metrics_path = CFG.metrics_dir / "strategy_comparison.csv"

    if not metrics_path.exists():
        raise FileNotFoundError("Metrics file not found. Run scripts/run_pipeline.py first.")

    metrics = pd.read_csv(metrics_path)

    required_cols = [
        "strategy",
        "sharpe_ratio",
        "max_drawdown",
        "critical_decision_count",
        "gate_call_rate",
        "lookahead_safe_rate",
    ]

    missing = [col for col in required_cols if col not in metrics.columns]
    if missing:
        raise ValueError(f"Missing required metric columns: {missing}")

    log_files = list(CFG.trade_logs_dir.glob("*.csv"))
    if not log_files:
        raise FileNotFoundError("No trade logs found.")

    for log_path in log_files:
        log = pd.read_csv(log_path)
        if "lookahead_safe" in log.columns:
            if not log["lookahead_safe"].fillna(True).all():
                raise RuntimeError(f"Look-ahead safety failed in {log_path.name}")

    print("All output validations passed.")


if __name__ == "__main__":
    main()
