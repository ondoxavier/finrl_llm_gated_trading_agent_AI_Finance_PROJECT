"""Multi-regime, multi-seed experiment orchestrator.

Runs ``run_pipeline.py`` for every (regime, seed) combination and aggregates
the results into a single summary table with mean ± std per strategy per regime.

Usage:
    python scripts/run_multi_experiment.py
    python scripts/run_multi_experiment.py --regimes bear_2022 covid_2020
    python scripts/run_multi_experiment.py --seeds 42 123 456
    python scripts/run_multi_experiment.py --use-openai-gate
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results" / "experiments"

DEFAULT_REGIMES = ["bear_2022", "covid_2020", "bull_2024"]
DEFAULT_SEEDS = [1, 42, 123, 456, 789]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-regime multi-seed experiments.")
    parser.add_argument("--regimes", nargs="+", default=DEFAULT_REGIMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--timesteps", type=int, default=100_000)
    parser.add_argument("--use-openai-gate", action="store_true")
    parser.add_argument("--openai-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing.")
    return parser.parse_args()


def run_single(regime: str, seed: int, timesteps: int,
               use_openai: bool, openai_model: str,
               output_dir: Path, dry_run: bool) -> bool:
    """Run a single pipeline experiment. Returns True on success."""
    cmd = [
        sys.executable, str(PROJECT_ROOT / "scripts" / "run_pipeline.py"),
        "--regime", regime,
        "--seed", str(seed),
        "--timesteps", str(timesteps),
        "--output-dir", str(output_dir),
        "--skip-plots",
    ]
    if use_openai:
        cmd += ["--use-openai-gate", "--openai-model", openai_model]

    tag = f"[{regime}/seed={seed}]"
    print(f"\n{'='*60}")
    print(f"{tag} Starting...")
    print(f"  Command: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    if dry_run:
        print(f"{tag} DRY RUN — skipping execution.")
        return True

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        print(f"\n{tag} *** FAILED (exit code {result.returncode}) ***")
        return False
    print(f"\n{tag} Completed successfully.")
    return True


def aggregate_results(regimes: list[str], seeds: list[int]) -> pd.DataFrame:
    """Load all per-run metrics and compute mean ± std per regime."""
    all_rows = []

    for regime in regimes:
        for seed in seeds:
            metrics_path = RESULTS_ROOT / f"{regime}_seed{seed}" / "metrics" / "strategy_comparison.json"
            if not metrics_path.exists():
                print(f"  WARNING: Missing results for {regime}/seed={seed}")
                continue

            with open(metrics_path) as f:
                data = json.load(f)

            for strategy, metrics in data.items():
                row = {"regime": regime, "seed": seed, "strategy": strategy}
                row.update(metrics)
                all_rows.append(row)

    if not all_rows:
        print("No results to aggregate!")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    # Compute mean ± std per (regime, strategy)
    key_metrics = ["cumulative_return", "annualized_return", "annualized_volatility",
                   "sharpe_ratio", "sortino_ratio", "max_drawdown", "gate_call_rate"]

    summary_rows = []
    for regime in regimes:
        regime_df = df[df["regime"] == regime]
        for strategy in regime_df["strategy"].unique():
            strat_df = regime_df[regime_df["strategy"] == strategy]
            row = {"regime": regime, "strategy": strategy, "n_seeds": len(strat_df)}
            for m in key_metrics:
                if m in strat_df.columns:
                    vals = strat_df[m].dropna()
                    row[f"{m}_mean"] = float(np.mean(vals))
                    row[f"{m}_std"] = float(np.std(vals))
            summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    return summary


def main() -> None:
    args = parse_args()

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    total = len(args.regimes) * len(args.seeds)
    completed = 0
    failed = 0

    print(f"Running {total} experiments: {len(args.regimes)} regimes × {len(args.seeds)} seeds")
    print(f"  Regimes: {args.regimes}")
    print(f"  Seeds:   {args.seeds}")
    print(f"  LLM:     {'ON' if args.use_openai_gate else 'OFF (fallback mode)'}")
    print()

    for regime in args.regimes:
        for seed in args.seeds:
            output_dir = RESULTS_ROOT / f"{regime}_seed{seed}"
            success = run_single(
                regime=regime, seed=seed,
                timesteps=args.timesteps,
                use_openai=args.use_openai_gate,
                openai_model=args.openai_model,
                output_dir=output_dir,
                dry_run=args.dry_run,
            )
            if success:
                completed += 1
            else:
                failed += 1

    print(f"\n{'='*60}")
    print(f"All experiments finished: {completed} OK, {failed} failed out of {total}.")
    print(f"{'='*60}\n")

    if not args.dry_run and completed > 0:
        print("Aggregating results...")
        summary = aggregate_results(args.regimes, args.seeds)
        if not summary.empty:
            summary_path = RESULTS_ROOT / "summary_mean_std.csv"
            summary.to_csv(summary_path, index=False)
            print(f"\nSummary saved to: {summary_path}")
            print(f"\n{summary.to_string(index=False)}")

            # Also save as JSON for easy parsing
            summary_json_path = RESULTS_ROOT / "summary_mean_std.json"
            summary.to_json(summary_json_path, orient="records", indent=2)


if __name__ == "__main__":
    main()
