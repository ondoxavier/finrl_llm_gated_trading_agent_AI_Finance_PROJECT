"""Strong financial baselines for ablation comparison.

Three deterministic strategies that any NeurIPS reviewer would expect:
1. Volatility Targeting — scales portfolio exposure to maintain a target vol
2. Drawdown Control — reduces exposure progressively as drawdown deepens
3. Random Gating — randomly modifies PPO actions when detector triggers (null baseline)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .critical_decision import CriticalDecisionDetector
from .lookahead import validate_point_in_time
from .trading_env import PortfolioTradingEnv
from .utils import normalize_weights


# ---------------------------------------------------------------------------
# 1. Volatility Targeting
# ---------------------------------------------------------------------------

def backtest_vol_targeting(
    model,
    env: PortfolioTradingEnv,
    vol_target: float = 0.25,
    lookback: int = 20,
    deterministic: bool = True,
) -> pd.DataFrame:
    """PPO + volatility targeting overlay.

    If realised portfolio vol over the last ``lookback`` days exceeds
    ``vol_target``, scale PPO weights toward cash (equal-weight) by
    the ratio ``vol_target / vol_realised``.
    """
    obs, _ = env.reset()
    done = False
    recent_returns: list[float] = []

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        proposed_weights = env.normalize_action(action)

        # Compute realised vol from recent portfolio returns
        if len(recent_returns) >= lookback:
            vol_realised = float(np.std(recent_returns[-lookback:]) * np.sqrt(252))
        else:
            vol_realised = 0.0

        if vol_realised > vol_target and vol_realised > 0:
            scale = vol_target / vol_realised
            n_assets = len(proposed_weights)
            equal_w = np.ones(n_assets) / n_assets
            adjusted = scale * proposed_weights + (1 - scale) * equal_w
            action_to_execute = normalize_weights(adjusted)
        else:
            action_to_execute = proposed_weights

        obs, reward, terminated, truncated, info = env.step(action_to_execute)
        recent_returns.append(float(reward))
        done = terminated or truncated

    history = env.get_history().reset_index(drop=True)
    history["critical_decision"] = False
    history["lookahead_safe"] = True
    return history


# ---------------------------------------------------------------------------
# 2. Drawdown Control
# ---------------------------------------------------------------------------

def backtest_drawdown_control(
    model,
    env: PortfolioTradingEnv,
    dd_levels: Optional[list[tuple[float, float]]] = None,
    recovery_threshold: float = -0.10,
    deterministic: bool = True,
) -> pd.DataFrame:
    """PPO + progressive drawdown control.

    ``dd_levels`` is a list of (drawdown_threshold, reduction_fraction) tuples,
    applied from least severe to most severe.  When drawdown recovers above
    ``recovery_threshold``, full exposure is restored.
    """
    if dd_levels is None:
        dd_levels = [
            (-0.15, 0.25),   # dd < -15% → reduce 25%
            (-0.25, 0.50),   # dd < -25% → reduce 50%
            (-0.35, 1.00),   # dd < -35% → 100% cash (equal-weight)
        ]
    dd_levels = sorted(dd_levels, key=lambda x: x[0])  # most severe first

    obs, _ = env.reset()
    done = False

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        proposed_weights = env.normalize_action(action)
        current_dd = env._current_drawdown()
        n_assets = len(proposed_weights)
        equal_w = np.ones(n_assets) / n_assets

        reduction = 0.0
        for dd_thresh, red_frac in dd_levels:
            if current_dd < dd_thresh:
                reduction = max(reduction, red_frac)

        if current_dd > recovery_threshold:
            reduction = 0.0

        if reduction > 0:
            adjusted = (1 - reduction) * proposed_weights + reduction * equal_w
            action_to_execute = normalize_weights(adjusted)
        else:
            action_to_execute = proposed_weights

        obs, reward, terminated, truncated, info = env.step(action_to_execute)
        done = terminated or truncated

    history = env.get_history().reset_index(drop=True)
    history["critical_decision"] = False
    history["lookahead_safe"] = True
    return history


# ---------------------------------------------------------------------------
# 3. Random Gating (Null Baseline)
# ---------------------------------------------------------------------------

def backtest_random_gating(
    model,
    env: PortfolioTradingEnv,
    critical_detector: CriticalDecisionDetector,
    seed: int = 42,
    deterministic: bool = True,
) -> pd.DataFrame:
    """PPO + random action modification when detector triggers.

    When the critical detector fires, randomly choose one of:
      - approve (use PPO weights as-is)
      - reduce  (blend 25% toward equal-weight)
      - hold    (keep previous weights)
    with uniform probability 1/3 each.
    """
    rng = np.random.RandomState(seed)
    obs, _ = env.reset()
    done = False
    gate_logs = []

    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        proposed_weights = env.normalize_action(action)
        previous_weights = env.weights.copy()
        feature_row = env.features.iloc[env.current_step]
        current_dd = env._current_drawdown()
        current_date = env.current_date()
        feature_date = env.feature_date()

        critical_result = critical_detector.detect(
            feature_row=feature_row,
            current_drawdown=current_dd,
            previous_weights=previous_weights,
            proposed_weights=proposed_weights,
        )

        if critical_result.is_critical:
            choice = rng.choice(["approve", "reduce", "hold"])
            n_assets = len(proposed_weights)
            equal_w = np.ones(n_assets) / n_assets

            if choice == "approve":
                action_to_execute = proposed_weights
            elif choice == "reduce":
                action_to_execute = normalize_weights(
                    0.75 * proposed_weights + 0.25 * equal_w
                )
            else:  # hold
                action_to_execute = previous_weights
        else:
            action_to_execute = proposed_weights
            choice = "no_trigger"

        pit_check = validate_point_in_time(current_date=current_date, feature_date=feature_date)

        gate_logs.append({
            "env_step": env.current_step,
            "decision_date": str(current_date.date()),
            "feature_date": str(feature_date.date()),
            "lookahead_safe": pit_check.is_safe,
            "critical_decision": bool(critical_result.is_critical),
            "random_choice": choice,
        })

        obs, reward, terminated, truncated, info = env.step(action_to_execute)
        done = terminated or truncated

    history = env.get_history().reset_index(drop=True)
    logs = pd.DataFrame(gate_logs).reset_index(drop=True)

    if len(history) != len(logs):
        min_len = min(len(history), len(logs))
        history = history.iloc[:min_len].reset_index(drop=True)
        logs = logs.iloc[:min_len].reset_index(drop=True)

    return pd.concat([history, logs], axis=1)
