from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .critical_decision import CriticalDecisionDetector
from .deepseek_gate import DeepSeekReasoningGate
from .lookahead import validate_point_in_time
from .trading_env import PortfolioTradingEnv


def backtest_model(
    model,
    env: PortfolioTradingEnv,
    critical_detector: Optional[CriticalDecisionDetector] = None,
    reasoning_gate: Optional[DeepSeekReasoningGate] = None,
    deterministic: bool = True,
) -> pd.DataFrame:
    """
    Backtest a model with optional critical decision detection and reasoning gate.

    Key V2 behavior:
    - The gate is not called on every step.
    - The gate is called only when critical_detector returns is_critical=True.
    - Every gate call includes a point-in-time safety check.
    """
    obs, _ = env.reset()
    done = False
    gate_logs = []

    while not done:
        action, _states = model.predict(obs, deterministic=deterministic)
        proposed_weights = env.normalize_action(action)
        previous_weights = env.weights.copy()

        feature_row = env.features.iloc[env.current_step]
        current_drawdown = env._current_drawdown()

        current_date = env.current_date()
        feature_date = env.feature_date()
        pit_check = validate_point_in_time(current_date=current_date, feature_date=feature_date)

        critical_result = None
        if critical_detector is not None:
            critical_result = critical_detector.detect(
                feature_row=feature_row,
                current_drawdown=current_drawdown,
                previous_weights=previous_weights,
                proposed_weights=proposed_weights,
            )

        is_critical = bool(critical_result.is_critical) if critical_result is not None else False
        trigger_reason = critical_result.reason_text() if critical_result is not None else "Critical detector disabled."

        if reasoning_gate is not None and is_critical:
            if not pit_check.is_safe:
                raise RuntimeError(pit_check.message)

            decision = reasoning_gate.apply(
                proposed_weights=proposed_weights,
                feature_row=feature_row,
                current_drawdown=current_drawdown,
                trigger_reasons=trigger_reason,
            )
            action_to_execute = decision.adjusted_weights

            gate_logs.append(
                {
                    "env_step": env.current_step,
                    "decision_date": str(current_date.date()),
                    "feature_date": str(feature_date.date()),
                    "lookahead_safe": pit_check.is_safe,
                    "lookahead_message": pit_check.message,
                    "critical_decision": True,
                    "trigger_reason": trigger_reason,
                    "gate_approved": decision.approved,
                    "gate_risk_level": decision.risk_level,
                    "gate_explanation": decision.explanation,
                    "gate_used_api": decision.used_api,
                }
            )
        else:
            action_to_execute = proposed_weights

            gate_logs.append(
                {
                    "env_step": env.current_step,
                    "decision_date": str(current_date.date()),
                    "feature_date": str(feature_date.date()),
                    "lookahead_safe": pit_check.is_safe,
                    "lookahead_message": pit_check.message,
                    "critical_decision": False,
                    "trigger_reason": trigger_reason,
                    "gate_approved": None,
                    "gate_risk_level": "not_called",
                    "gate_explanation": "Reasoning gate not called because no critical trigger was detected.",
                    "gate_used_api": False,
                }
            )

        obs, reward, terminated, truncated, info = env.step(action_to_execute)
        done = terminated or truncated

    history = env.get_history().reset_index(drop=True)
    logs = pd.DataFrame(gate_logs).reset_index(drop=True)

    if len(history) != len(logs):
        min_len = min(len(history), len(logs))
        history = history.iloc[:min_len].reset_index(drop=True)
        logs = logs.iloc[:min_len].reset_index(drop=True)

    return pd.concat([history, logs], axis=1)


def backtest_equal_weight(
    prices: pd.DataFrame,
    initial_cash: float = 100_000.0,
    transaction_cost_pct: float = 0.0,
) -> pd.DataFrame:
    assets = prices.columns.tolist()
    weights = np.ones(len(assets)) / len(assets)

    values = [initial_cash]
    records = []

    for i in range(len(prices) - 1):
        ret = prices.iloc[i + 1].values / prices.iloc[i].values - 1
        daily_return = float(np.dot(weights, ret) - transaction_cost_pct)
        value = values[-1] * (1 + daily_return)
        values.append(value)

        records.append(
            {
                "date": str(pd.Timestamp(prices.index[i + 1]).date()),
                "portfolio_value": value,
                "daily_return": daily_return,
                "turnover": 0.0,
                "critical_decision": False,
                "lookahead_safe": True,
                **{f"weight_{asset}": float(w) for asset, w in zip(assets, weights)},
            }
        )

    return pd.DataFrame(records)


def backtest_buy_hold(
    benchmark_prices: pd.Series,
    initial_cash: float = 100_000.0,
) -> pd.DataFrame:
    benchmark_prices = benchmark_prices.dropna()
    values = initial_cash * benchmark_prices / benchmark_prices.iloc[0]
    daily_returns = values.pct_change().fillna(0.0)

    return pd.DataFrame(
        {
            "date": [str(pd.Timestamp(d).date()) for d in values.index],
            "portfolio_value": values.values,
            "daily_return": daily_returns.values,
            "turnover": 0.0,
            "critical_decision": False,
            "lookahead_safe": True,
        }
    )
