"""Full backtest pipeline with all 8 strategies.

CLI arguments allow overriding regime, seed, output dir, and LLM gate flag
so that ``run_multi_experiment.py`` can call this script programmatically.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.backtester import backtest_buy_hold, backtest_equal_weight, backtest_model
from src.baselines import (
    backtest_drawdown_control,
    backtest_random_gating,
    backtest_vol_targeting,
)
from src.config import CFG, REGIME_PRESETS, ProjectConfig
from src.critical_decision import CriticalDecisionDetector
from src.data_loader import download_ohlcv, pivot_close
from src.reasoning_gate import LLMReasoningGate
from src.feature_engineering import add_features, make_feature_matrices
from src.metrics import compare_strategies
from src.plots import plot_drawdowns, plot_equity_curves, plot_metric_bar
from src.trading_env import PortfolioTradingEnv
from src.train_agent import train_ppo_agent
from src.utils import save_json, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FinRL LLM-Gated trading pipeline.")
    parser.add_argument("--regime", type=str, default=None,
                        choices=list(REGIME_PRESETS.keys()),
                        help="Market regime preset (overrides date fields).")
    parser.add_argument("--seed", type=int, default=None,
                        help="PPO training seed (overrides config).")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Custom output directory for this run.")
    parser.add_argument("--use-openai-gate", action="store_true")
    parser.add_argument("--openai-model", type=str,
                        default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    parser.add_argument("--skip-plots", action="store_true",
                        help="Skip plot generation (faster batch runs).")
    return parser.parse_args()


def make_env(prices, features, cfg: ProjectConfig) -> PortfolioTradingEnv:
    return PortfolioTradingEnv(
        prices=prices,
        features=features,
        initial_cash=cfg.initial_cash,
        transaction_cost_pct=cfg.transaction_cost_pct,
        max_position_weight=cfg.max_position_weight,
    )


def main() -> None:
    args = parse_args()

    # ── Build config ──────────────────────────────────────────────────
    if args.regime:
        seed = args.seed if args.seed is not None else 42
        out = Path(args.output_dir) if args.output_dir else None
        cfg = ProjectConfig.for_regime(args.regime, seed=seed, output_dir=out)
    else:
        cfg = ProjectConfig()
        if args.seed is not None:
            cfg.seed = args.seed
        if args.output_dir:
            out = Path(args.output_dir)
            cfg.results_dir = out
            cfg.figures_dir = out / "figures"
            cfg.metrics_dir = out / "metrics"
            cfg.trade_logs_dir = out / "trade_logs"
            cfg.reports_dir = out / "reports"
            cfg.models_dir = out / "models"

    if args.timesteps is not None:
        cfg.total_timesteps = args.timesteps

    cfg.ensure_dirs()
    set_global_seed(cfg.seed)

    tag = f"[regime={args.regime or 'default'} seed={cfg.seed}]"

    # ── 1 / Data ──────────────────────────────────────────────────────
    print(f"{tag} 1/8 Downloading data...")
    all_tickers = cfg.tickers + [cfg.benchmark]
    raw_path = cfg.data_raw_dir / "ohlcv_all.csv"
    raw = download_ohlcv(all_tickers, cfg.start_date, cfg.end_date, raw_path)

    # ── 2 / Features ──────────────────────────────────────────────────
    print(f"{tag} 2/8 Computing features...")
    features_all = add_features(raw)
    features_all.to_csv(cfg.data_processed_dir / "features_all.csv", index=False)

    stock_data = features_all[features_all["Ticker"].isin(cfg.tickers)].copy()
    benchmark_data = features_all[features_all["Ticker"] == cfg.benchmark].copy()

    prices, features = make_feature_matrices(stock_data)

    train_mask = prices.index <= pd.to_datetime(cfg.train_end_date)
    test_mask = prices.index >= pd.to_datetime(cfg.test_start_date)

    train_prices = prices.loc[train_mask]
    train_features = features.loc[train_mask]
    test_prices = prices.loc[test_mask]
    test_features = features.loc[test_mask]

    # ── 3 / Environments ──────────────────────────────────────────────
    print(f"{tag} 3/8 Creating environments...")
    train_env = make_env(train_prices, train_features, cfg)

    # ── 4 / PPO Training ──────────────────────────────────────────────
    print(f"{tag} 4/8 Training PPO (seed={cfg.seed})...")
    model_path = cfg.models_dir / "ppo_baseline" / "ppo_trading_agent"
    model = train_ppo_agent(
        env=train_env,
        model_path=model_path,
        total_timesteps=cfg.total_timesteps,
        seed=cfg.seed,
    )

    # ── 5 / Detectors & gates ─────────────────────────────────────────
    print(f"{tag} 5/8 Initializing detectors and gates...")
    critical_detector = CriticalDecisionDetector(
        assets=cfg.tickers,
        volatility_threshold=cfg.volatility_threshold,
        rsi_overbought=cfg.rsi_overbought,
        rsi_oversold=cfg.rsi_oversold,
        drawdown_warning=cfg.drawdown_warning,
        momentum_reversal_threshold=cfg.momentum_reversal_threshold,
        indicator_disagreement_threshold=cfg.indicator_disagreement_threshold,
        excessive_turnover_threshold=cfg.excessive_turnover_threshold,
    )

    reasoning_gate = LLMReasoningGate(
        assets=cfg.tickers,
        volatility_threshold=cfg.volatility_threshold,
        rsi_overbought=cfg.rsi_overbought,
        rsi_oversold=cfg.rsi_oversold,
        drawdown_warning=cfg.drawdown_warning,
        openai_model=args.openai_model,
        use_openai=args.use_openai_gate,
    )

    rule_only_gate = LLMReasoningGate(
        assets=cfg.tickers,
        volatility_threshold=cfg.volatility_threshold,
        rsi_overbought=cfg.rsi_overbought,
        rsi_oversold=cfg.rsi_oversold,
        drawdown_warning=cfg.drawdown_warning,
        use_openai=False,
    )

    # ── 6 / Backtesting all strategies ────────────────────────────────
    print(f"{tag} 6/8 Backtesting 8 strategies...")

    # S1: PPO Baseline
    ppo_history = backtest_model(model=model, env=make_env(test_prices, test_features, cfg))

    # S2: PPO + Rule Gate
    ppo_rule_gate_history = backtest_model(
        model=model, env=make_env(test_prices, test_features, cfg),
        critical_detector=critical_detector, reasoning_gate=rule_only_gate,
    )

    # S3: PPO + LLM Gate
    ppo_llm_gate_history = backtest_model(
        model=model, env=make_env(test_prices, test_features, cfg),
        critical_detector=critical_detector, reasoning_gate=reasoning_gate,
    )

    # S4: PPO + Vol Targeting
    vol_target_history = backtest_vol_targeting(
        model=model, env=make_env(test_prices, test_features, cfg),
    )

    # S5: PPO + Drawdown Control
    dd_control_history = backtest_drawdown_control(
        model=model, env=make_env(test_prices, test_features, cfg),
    )

    # S6: PPO + Random Gating
    random_gate_history = backtest_random_gating(
        model=model, env=make_env(test_prices, test_features, cfg),
        critical_detector=critical_detector, seed=cfg.seed,
    )

    # S7: Equal Weight
    equal_weight_history = backtest_equal_weight(test_prices, initial_cash=cfg.initial_cash)

    # S8: QQQ Buy & Hold
    benchmark_close = pivot_close(benchmark_data)[cfg.benchmark]
    benchmark_close = benchmark_close[benchmark_close.index >= pd.to_datetime(cfg.test_start_date)]
    qqq_history = backtest_buy_hold(benchmark_close, initial_cash=cfg.initial_cash)

    histories = {
        "QQQ Buy & Hold": qqq_history,
        "Equal Weight Mag7": equal_weight_history,
        "PPO Baseline": ppo_history,
        "PPO + Vol Target": vol_target_history,
        "PPO + DD Control": dd_control_history,
        "PPO + Random Gate": random_gate_history,
        "PPO + Rule Gate": ppo_rule_gate_history,
        "PPO + LLM Gate": ppo_llm_gate_history,
    }

    # ── 7 / Save ──────────────────────────────────────────────────────
    print(f"{tag} 7/8 Saving metrics...")
    for name, hist in histories.items():
        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("&", "and")
            .replace("+", "plus")
            .replace("/", "_")
        )
        hist.to_csv(cfg.trade_logs_dir / f"{safe_name}.csv", index=False)

    metrics_df = compare_strategies(histories)
    metrics_df.to_csv(cfg.metrics_dir / "strategy_comparison.csv")
    save_json(metrics_df.to_dict(orient="index"), cfg.metrics_dir / "strategy_comparison.json")

    print(metrics_df.to_string())

    # ── 8 / Figures ───────────────────────────────────────────────────
    if not args.skip_plots:
        print(f"{tag} 8/8 Creating figures...")
        plot_equity_curves(histories, cfg.figures_dir / "equity_curves.png")
        plot_drawdowns(histories, cfg.figures_dir / "drawdowns.png")
        plot_metric_bar(metrics_df, "sharpe_ratio", cfg.figures_dir / "sharpe_ratio.png")
        plot_metric_bar(metrics_df, "max_drawdown", cfg.figures_dir / "max_drawdown.png")
    else:
        print(f"{tag} 8/8 Skipping plots (batch mode).")

    print(f"\n{tag} Pipeline completed.")
    print(f"  Metrics: {cfg.metrics_dir}")
    print(f"  Logs:    {cfg.trade_logs_dir}")


if __name__ == "__main__":
    main()
