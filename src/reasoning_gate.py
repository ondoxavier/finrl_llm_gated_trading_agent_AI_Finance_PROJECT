from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from dotenv import load_dotenv

from .utils import normalize_weights

load_dotenv()


@dataclass
class GateDecision:
    """Decision returned by the reasoning gate."""

    approved: bool
    adjusted_weights: np.ndarray
    risk_level: str
    explanation: str
    used_api: bool = False
    raw_response: Optional[dict] = None


class LLMReasoningGate:
    """
    Critical reasoning gate with optional OpenAI API support.

    The gate can run in two modes:
    1. OpenAI mode: strict JSON response with a schema.
    2. Offline fallback mode: deterministic rule-based logic.

    In both modes, the gate is designed to be called only after a critical
    decision has been detected by CriticalDecisionDetector.
    """

    def __init__(
        self,
        assets: List[str],
        volatility_threshold: float = 0.035,
        rsi_overbought: float = 75.0,
        rsi_oversold: float = 25.0,
        drawdown_warning: float = -0.10,
        openai_api_key: Optional[str] = None,
        openai_model: Optional[str] = None,
        openai_base_url: Optional[str] = None,
        use_openai: bool = False,
    ):
        self.assets = assets
        self.volatility_threshold = volatility_threshold
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.drawdown_warning = drawdown_warning

        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "").strip() or os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.openai_model = openai_model or os.getenv("OPENAI_MODEL", "").strip() or os.getenv("DEEPSEEK_MODEL", "gpt-4o-mini").strip()
        self.openai_base_url = openai_base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
        self.use_openai = bool(use_openai and self.openai_api_key)
    def apply(
        self,
        proposed_weights: np.ndarray,
        feature_row: pd.Series,
        current_drawdown: float,
        trigger_reasons: str = "",
    ) -> GateDecision:
        """Validate or adjust a proposed PPO action."""
        if self.use_openai:
            try:
                return self._openai_gate(
                    proposed_weights=proposed_weights,
                    feature_row=feature_row,
                    current_drawdown=current_drawdown,
                    trigger_reasons=trigger_reasons,
                )
            except Exception as exc:
                fallback = self._rule_based_gate(
                    proposed_weights=proposed_weights,
                    feature_row=feature_row,
                    current_drawdown=current_drawdown,
                    trigger_reasons=trigger_reasons,
                )
                fallback.explanation = (
                    f"OpenAI gate failed; fallback rule-based gate used. Error: {exc}. "
                    + fallback.explanation
                )
                fallback.used_api = False
                return fallback

        return self._rule_based_gate(
            proposed_weights=proposed_weights,
            feature_row=feature_row,
            current_drawdown=current_drawdown,
            trigger_reasons=trigger_reasons,
        )

    def _market_snapshot(self, feature_row: pd.Series) -> Dict[str, Dict[str, float]]:
        """Build a compact point-in-time market snapshot for the LLM."""
        snapshot: Dict[str, Dict[str, float]] = {}
        keys = [
            "return_1d",
            "return_5d",
            "volatility_20d",
            "sma_gap_20_50",
            "rsi_14",
            "macd_hist",
            "macd_hist_change",
            "cci_20",
            "adx_14",
        ]

        for asset in self.assets:
            snapshot[asset] = {}
            for key in keys:
                value = feature_row.get(f"{asset}_{key}", None)
                try:
                    snapshot[asset][key] = float(value)
                except Exception:
                    snapshot[asset][key] = 0.0

        return snapshot

    def _openai_gate(
        self,
        proposed_weights: np.ndarray,
        feature_row: pd.Series,
        current_drawdown: float,
        trigger_reasons: str = "",
    ) -> GateDecision:
        """Call the OpenAI API and force a structured JSON decision."""
        from openai import OpenAI

        client_kwargs = {"api_key": self.openai_api_key}
        if self.openai_base_url:
            client_kwargs["base_url"] = self.openai_base_url

        client = OpenAI(**client_kwargs)

        proposed_weights = normalize_weights(proposed_weights)
        proposed_weight_dict = {
            asset: float(weight) for asset, weight in zip(self.assets, proposed_weights)
        }

        snapshot = self._market_snapshot(feature_row)

        schema = {
            "type": "object",
            "properties": {
                "approved": {"type": "boolean"},
                "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
                "adjusted_weights": {
                    "type": "object",
                    "properties": {asset: {"type": "number"} for asset in self.assets},
                    "required": self.assets,
                    "additionalProperties": False,
                },
                "rationale": {"type": "string"},
            },
            "required": ["approved", "risk_level", "adjusted_weights", "rationale"],
            "additionalProperties": False,
        }

        system_prompt = """
You are a risk-control layer for a reinforcement learning trading agent.

Important rules:
- Use only the point-in-time market snapshot provided by the user.
- Do not use future prices, future returns, future benchmark performance, or outside future knowledge.
- Do not provide hidden chain-of-thought.
- Return only the requested JSON object.
- Adjust weights only when risk control is justified.
- Adjusted weights must be non-negative and must sum approximately to 1.
""".strip()

        user_prompt = {
            "assets": self.assets,
            "critical_trigger_reasons": trigger_reasons,
            "proposed_weights": proposed_weight_dict,
            "current_portfolio_drawdown": float(current_drawdown),
            "market_snapshot_at_time_t": snapshot,
            "task": (
                "Approve or adjust the proposed PPO portfolio weights. "
                "Explain briefly without revealing hidden chain-of-thought."
            ),
        }

        completion = client.chat.completions.create(
            model=self.openai_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_prompt)},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "trading_gate_decision",
                    "strict": True,
                    "schema": schema,
                },
            },
        )

        content = completion.choices[0].message.content
        parsed = json.loads(content)

        adjusted = np.array(
            [float(parsed["adjusted_weights"][asset]) for asset in self.assets],
            dtype=float,
        )
        adjusted = normalize_weights(adjusted)

        return GateDecision(
            approved=bool(parsed["approved"]),
            adjusted_weights=adjusted,
            risk_level=str(parsed["risk_level"]),
            explanation=str(parsed["rationale"]),
            used_api=True,
            raw_response=parsed,
        )

    def _rule_based_gate(
        self,
        proposed_weights: np.ndarray,
        feature_row: pd.Series,
        current_drawdown: float,
        trigger_reasons: str = "",
    ) -> GateDecision:
        """
        Bidirectional deterministic fallback gate.

        The gate can:
        - REDUCE exposure when multiple bearish signals align (high vol + overbought + negative trend).
        - INCREASE exposure mildly when oversold conditions coincide with positive momentum signals.
        - APPROVE the PPO action unchanged when signals are mixed or neutral.

        This bidirectionality allows the gate to act as a genuine risk-aware
        amplifier rather than a permanent brake on PPO gains.
        """
        weights = normalize_weights(proposed_weights)
        reasons = []
        risk_score = 0
        opportunity_score = 0

        for i, asset in enumerate(self.assets):
            rsi = float(feature_row.get(f"{asset}_rsi_14", 50.0))
            vol = float(feature_row.get(f"{asset}_volatility_20d", 0.0))
            macd_hist = float(feature_row.get(f"{asset}_macd_hist", 0.0))
            macd_hist_change = float(feature_row.get(f"{asset}_macd_hist_change", 0.0))
            sma_gap = float(feature_row.get(f"{asset}_sma_gap_20_50", 0.0))

            # ── BEARISH CONDITIONS: reduce exposure ──
            if vol > self.volatility_threshold and rsi > self.rsi_overbought:
                # Extreme overheating: high vol + overbought → significant reduction
                weights[i] *= 0.55
                reasons.append(
                    f"{asset}: exposure reduced (extreme overheating — volatility={vol:.3f}, RSI={rsi:.1f})."
                )
                risk_score += 3
            elif vol > self.volatility_threshold and macd_hist < 0 and sma_gap < 0:
                # High vol + bearish trend → moderate reduction
                weights[i] *= 0.75
                reasons.append(
                    f"{asset}: exposure reduced (high vol + bearish trend — volatility={vol:.3f})."
                )
                risk_score += 2
            elif vol > self.volatility_threshold:
                # Mild vol spike alone → slight reduction
                weights[i] *= 0.90
                reasons.append(
                    f"{asset}: exposure slightly reduced (elevated volatility={vol:.3f})."
                )
                risk_score += 1

            # ── BULLISH CONDITIONS: increase exposure mildly ──
            # Only increase if: oversold RSI + improving MACD + positive SMA gap
            elif (
                rsi < self.rsi_oversold
                and macd_hist > 0
                and macd_hist_change > 0
                and sma_gap > -0.02   # short-term trend not too negative
            ):
                weights[i] = min(weights[i] * 1.12, self.max_position_weight if hasattr(self, 'max_position_weight') else 0.35)
                reasons.append(
                    f"{asset}: exposure mildly increased (oversold RSI={rsi:.1f} + positive MACD momentum)."
                )
                opportunity_score += 2
            elif rsi < self.rsi_oversold and macd_hist > 0:
                # Weaker bullish signal → very mild increase
                weights[i] = min(weights[i] * 1.06, 0.35)
                reasons.append(
                    f"{asset}: exposure slightly increased (oversold RSI={rsi:.1f} + positive MACD)."
                )
                opportunity_score += 1

        # ── PORTFOLIO-LEVEL DRAWDOWN PROTECTION ──
        if current_drawdown < self.drawdown_warning:
            equal_weight = np.ones(len(weights)) / len(weights)
            # Only blend toward equal-weight if bearish signals dominate
            if risk_score > opportunity_score:
                weights = 0.75 * weights + 0.25 * equal_weight
                reasons.append(
                    f"Portfolio risk blended toward equal-weight (drawdown={current_drawdown:.2%} exceeds threshold)."
                )
                risk_score += 2

        weights = normalize_weights(weights)

        # ── DECISION LOGIC ──
        # Approve if no meaningful adjustments were made (signals neutral)
        approved = len(reasons) == 0

        total_score = risk_score - opportunity_score
        if total_score >= 4:
            risk_level = "high"
        elif total_score >= 2:
            risk_level = "medium"
        elif total_score >= 0:
            risk_level = "low"
        else:
            # Net positive signal: opportunity mode
            risk_level = "low"

        if approved:
            explanation = "PPO action approved — no critical risk or opportunity signal detected."
        elif opportunity_score > risk_score:
            explanation = "Weights adjusted upward: oversold opportunity signals detected."
        else:
            explanation = "Weights adjusted downward: risk reduction triggered."

        if trigger_reasons:
            explanation += f" Trigger(s): {trigger_reasons}."

        if reasons:
            explanation += " " + " ".join(reasons)

        return GateDecision(
            approved=approved,
            adjusted_weights=weights,
            risk_level=risk_level,
            explanation=explanation.strip(),
            used_api=False,
            raw_response=None,
        )
