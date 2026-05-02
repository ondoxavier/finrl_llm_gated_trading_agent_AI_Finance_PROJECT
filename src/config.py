from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Market-regime presets: (start_date, train_end_date, test_start_date, end_date)
# ---------------------------------------------------------------------------
REGIME_PRESETS: Dict[str, dict] = {
    "bear_2022": {
        "start_date": "2018-01-01",
        "train_end_date": "2021-12-31",
        "test_start_date": "2022-01-01",
        "end_date": "2022-12-31",
    },
    "covid_2020": {
        "start_date": "2016-01-01",
        "train_end_date": "2019-12-31",
        "test_start_date": "2020-01-01",
        "end_date": "2020-12-31",
    },
    "bull_2024": {
        "start_date": "2020-01-01",
        "train_end_date": "2023-12-31",
        "test_start_date": "2024-01-01",
        "end_date": "2025-12-31",
    },
}


@dataclass
class ProjectConfig:
    """Central project configuration.

    Not frozen so that CLI arguments can override fields at runtime.
    Use :meth:`for_regime` to get a config preset for a specific market regime.
    """

    root_dir: Path = Path(__file__).resolve().parents[1]

    data_raw_dir: Path = root_dir / "data" / "raw"
    data_processed_dir: Path = root_dir / "data" / "processed"
    models_dir: Path = root_dir / "models"
    results_dir: Path = root_dir / "results"
    figures_dir: Path = root_dir / "results" / "figures"
    metrics_dir: Path = root_dir / "results" / "metrics"
    trade_logs_dir: Path = root_dir / "results" / "trade_logs"
    reports_dir: Path = root_dir / "results" / "reports"

    tickers: List[str] = field(
        default_factory=lambda: ["NVDA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "TSLA"]
    )
    benchmark: str = "QQQ"

    # Default dates (bear_2022 regime)
    start_date: str = "2018-01-01"
    train_end_date: str = "2021-12-31"
    test_start_date: str = "2022-01-01"
    end_date: str = "2022-12-31"

    initial_cash: float = 100_000.0
    transaction_cost_pct: float = 0.001
    max_position_weight: float = 0.35

    seed: int = 42
    total_timesteps: int = 100_000

    # Critical-decision detector thresholds
    volatility_threshold: float = 0.055
    rsi_overbought: float = 85.0
    rsi_oversold: float = 15.0
    drawdown_warning: float = -0.20
    momentum_reversal_threshold: float = 0.025
    indicator_disagreement_threshold: int = 3
    excessive_turnover_threshold: float = 0.70

    def ensure_dirs(self) -> None:
        for path in [
            self.data_raw_dir,
            self.data_processed_dir,
            self.models_dir,
            self.results_dir,
            self.figures_dir,
            self.metrics_dir,
            self.trade_logs_dir,
            self.reports_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

    @classmethod
    def for_regime(cls, regime: str, seed: int = 42, output_dir: Optional[Path] = None) -> "ProjectConfig":
        """Return a config preset for a specific market regime and seed."""
        if regime not in REGIME_PRESETS:
            raise ValueError(f"Unknown regime '{regime}'. Choose from: {list(REGIME_PRESETS.keys())}")

        cfg = cls()
        preset = REGIME_PRESETS[regime]
        cfg.start_date = preset["start_date"]
        cfg.train_end_date = preset["train_end_date"]
        cfg.test_start_date = preset["test_start_date"]
        cfg.end_date = preset["end_date"]
        cfg.seed = seed

        if output_dir is not None:
            cfg.results_dir = output_dir
            cfg.figures_dir = output_dir / "figures"
            cfg.metrics_dir = output_dir / "metrics"
            cfg.trade_logs_dir = output_dir / "trade_logs"
            cfg.reports_dir = output_dir / "reports"
            cfg.models_dir = output_dir / "models"

        return cfg


CFG = ProjectConfig()
