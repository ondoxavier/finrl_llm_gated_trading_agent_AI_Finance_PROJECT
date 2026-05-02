from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class CriticalDecisionResult:
    """Stores whether the current decision requires reasoning-gate intervention."""

    is_critical: bool
    reasons: List[str] = field(default_factory=list)
    trigger_values: Dict[str, float | str] = field(default_factory=dict)

    def reason_text(self) -> str:
        if not self.reasons:
            return "No critical trigger detected."
        return " | ".join(self.reasons)


class CriticalDecisionDetector:
    """
    Detect whether a PPO-proposed trading action is critical.

    The detector uses only point-in-time information:
    - current feature row
    - current drawdown
    - previous weights
    - proposed weights

    It does not use future returns or future prices.
    """

    def __init__(
        self,
        assets: list[str],
        volatility_threshold: float = 0.035,
        rsi_overbought: float = 75.0,
        rsi_oversold: float = 25.0,
        drawdown_warning: float = -0.10,
        momentum_reversal_threshold: float = 0.015,
        indicator_disagreement_threshold: int = 2,
        excessive_turnover_threshold: float = 0.35,
    ):
        self.assets = assets
        self.volatility_threshold = volatility_threshold
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.drawdown_warning = drawdown_warning
        self.momentum_reversal_threshold = momentum_reversal_threshold
        self.indicator_disagreement_threshold = indicator_disagreement_threshold
        self.excessive_turnover_threshold = excessive_turnover_threshold

    def detect(
        self,
        feature_row: pd.Series,
        current_drawdown: float,
        previous_weights: np.ndarray,
        proposed_weights: np.ndarray,
    ) -> CriticalDecisionResult:
        reasons: list[str] = []
        trigger_values: dict[str, float | str] = {}

        previous_weights = np.asarray(previous_weights, dtype=float)
        proposed_weights = np.asarray(proposed_weights, dtype=float)
        turnover = float(np.abs(proposed_weights - previous_weights).sum())

        if turnover >= self.excessive_turnover_threshold:
            reasons.append(f"Excessive turnover detected: turnover={turnover:.3f}.")
            trigger_values["turnover"] = turnover

        if current_drawdown <= self.drawdown_warning:
            reasons.append(f"Large portfolio drawdown detected: drawdown={current_drawdown:.2%}.")
            trigger_values["drawdown"] = float(current_drawdown)

        for asset in self.assets:
            rsi = float(feature_row.get(f"{asset}_rsi_14", 50.0))
            vol = float(feature_row.get(f"{asset}_volatility_20d", 0.0))
            ret_5d = float(feature_row.get(f"{asset}_return_5d", 0.0))
            macd_hist = float(feature_row.get(f"{asset}_macd_hist", 0.0))
            macd_hist_change = float(feature_row.get(f"{asset}_macd_hist_change", 0.0))
            sma_gap = float(feature_row.get(f"{asset}_sma_gap_20_50", 0.0))

            if vol >= self.volatility_threshold:
                reasons.append(f"{asset}: high volatility={vol:.3f}.")
                trigger_values[f"{asset}_volatility"] = vol

            if rsi >= self.rsi_overbought:
                reasons.append(f"{asset}: overbought RSI={rsi:.1f}.")
                trigger_values[f"{asset}_rsi"] = rsi

            if rsi <= self.rsi_oversold:
                reasons.append(f"{asset}: oversold RSI={rsi:.1f}.")
                trigger_values[f"{asset}_rsi"] = rsi

            if abs(ret_5d) >= self.momentum_reversal_threshold and np.sign(ret_5d) != np.sign(macd_hist_change):
                reasons.append(
                    f"{asset}: possible momentum reversal, return_5d={ret_5d:.3f}, "
                    f"macd_hist_change={macd_hist_change:.3f}."
                )
                trigger_values[f"{asset}_return_5d"] = ret_5d
                trigger_values[f"{asset}_macd_hist_change"] = macd_hist_change

            disagreement_count = 0

            # Signal 1: RSI says overbought while PPO wants high exposure.
            asset_index = self.assets.index(asset)
            if rsi >= self.rsi_overbought and proposed_weights[asset_index] > previous_weights[asset_index]:
                disagreement_count += 1

            # Signal 2: MACD negative but PPO increases exposure.
            if macd_hist < 0 and proposed_weights[asset_index] > previous_weights[asset_index]:
                disagreement_count += 1

            # Signal 3: short trend weaker than long trend but PPO increases exposure.
            if sma_gap < 0 and proposed_weights[asset_index] > previous_weights[asset_index]:
                disagreement_count += 1

            # Signal 4: RSI oversold but PPO strongly reduces exposure.
            if rsi <= self.rsi_oversold and proposed_weights[asset_index] < previous_weights[asset_index] * 0.75:
                disagreement_count += 1

            if disagreement_count >= self.indicator_disagreement_threshold:
                reasons.append(f"{asset}: disagreement between PPO action and technical indicators.")
                trigger_values[f"{asset}_indicator_disagreement_count"] = disagreement_count

        return CriticalDecisionResult(
            is_critical=len(reasons) > 0,
            reasons=reasons,
            trigger_values=trigger_values,
        )
