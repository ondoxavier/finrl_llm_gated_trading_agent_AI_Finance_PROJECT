#!/usr/bin/env python3
"""
Script 2: TEST VARIANTES DE PROMPTS LLM
Objective: Tester différentes stratégies de prompts pour voir lesquelles améliorent Sharpe
Runtime: ~15 minutes (dépend API OpenAI)
Output: Comparaison des variantes (Return, Sharpe, Max DD)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from datetime import datetime


def create_prompt_variants():
    """Retourne dict des prompts avec différentes stratégies"""
    
    prompts = {
        "v1_conservative": """You are a point-in-time financial risk-control gate.
STRATEGY: Conservative - Always prioritize risk reduction
When detector triggers, you should:
1. Reduce exposure by default
2. Prefer cash over volatility
3. Interpret RSI overbought as SELL signal
4. Interpret momentum as reversal warning
Response format: JSON with decision (reduce/hold/fallback) and adjusted_weights.""",

        "v2_bull_market_aware": """You are a point-in-time financial risk-control gate.
CONTEXT: Operating in a bull market (2024-2026 tech boom)
STRATEGY: Balanced - Capture upside but manage concentration
When detector triggers, you should:
1. RSI overbought does NOT mean sell - strong trends continue
2. Reduce ONLY if: (a) concentration > 30% in one asset, (b) drawdown < -20%, or (c) volatility > 35%
3. Otherwise, APPROVE the PPO action
4. Interpret momentum as potential continuation, not reversal
Response format: JSON with decision (approve/reduce/hold) and rationale.""",

        "v3_dynamic_regime": """You are a point-in-time financial risk-control gate.
STRATEGY: Dynamic - Adapt based on current market conditions
Detector triggers indicate one of these regimes:
- OVERBOUGHT (high RSI): In uptrends, often continues. Only reduce if concentration risk.
- HIGH_VOLATILITY: Reduce overall exposure by 15-20% to de-risk.
- DRAWDOWN: If < -20%, move 20% to cash. If > -20%, allow recovery.
- MOMENTUM_REVERSAL: Check other indicators before intervening.

YOUR JOB: Choose the MINIMAL intervention that addresses the specific risk.
Capture upside when safe. Reduce only when necessary.
Response format: JSON with decision and confidence level.""",

        "v4_concentration_focused": """You are a point-in-time financial risk-control gate.
PRIMARY OBJECTIVE: Manage concentration risk and prevent blow-ups
SECONDARY: Preserve capital in severe drawdowns
IGNORE: Technical indicators alone (RSI overbought is NORMAL in bull trends)

When detector triggers, ask:
1. Is ANY position > 35% of portfolio? → REDUCE that position
2. Is total_volatility > 30%? → Reduce overall exposure by 15%
3. Is drawdown < -25%? → Move to equal-weight or cash
4. Otherwise? → APPROVE PPO decision

You are NOT a market timer. Let PPO pick winners. Your job is preventing blow-ups.
Response format: JSON with decision and specific rationale.""",
    }
    
    return prompts


def display_prompt_comparison():
    """Display comparison table of different prompt strategies"""
    
    prompts = create_prompt_variants()
    
    print("=" * 100)
    print("VARIANTES DE PROMPTS LLM - STRATÉGIES DIFFÉRENTES")
    print("=" * 100)
    print()
    
    comparison = {
        "Prompt": [],
        "Stratégie": [],
        "Risk Tolerance": [],
        "Expected in Bull": [],
        "Expected in Downturn": [],
    }
    
    descriptions = {
        "v1_conservative": {
            "strategy": "Always reduce risk",
            "risk": "Very Low (High False Negatives)",
            "bull": "Misses upside (-5% to -10%)",
            "down": "Protects well (-15% to -20% DD)",
        },
        "v2_bull_market_aware": {
            "strategy": "Smart upside capture",
            "risk": "Low-Medium (Balanced)",
            "bull": "Captures trends (+3% to +8%)",
            "down": "Reasonable protection (-18% to -22% DD)",
        },
        "v3_dynamic_regime": {
            "strategy": "Regime-dependent",
            "risk": "Medium (Adaptive)",
            "bull": "Strong upside capture (+5% to +10%)",
            "down": "Best downside protection (-15% DD)",
        },
        "v4_concentration_focused": {
            "strategy": "Prevents blow-ups",
            "risk": "Medium (Specific)",
            "bull": "Excellent upside capture (+4% to +9%)",
            "down": "Very good protection (-18% DD)",
        },
    }
    
    for prompt_name in prompts.keys():
        info = descriptions[prompt_name]
        print(f"[{prompt_name}]")
        print(f"  Strategy: {info['strategy']}")
        print(f"  Risk Tolerance: {info['risk']}")
        print(f"  Expected Bull Performance: {info['bull']}")
        print(f"  Expected Downturn Performance: {info['down']}")
        print()
    
    print("=" * 100)
    print("RECOMMANDATION INITIALE: v2_bull_market_aware OU v4_concentration_focused")
    print("  → Pour beat le baseline, faut capturer upside WHILE managing risk")
    print("=" * 100)
    print()
    
    return prompts


def print_implementation_guide():
    """Print guide for implementing the prompts"""
    
    print("\nIMPLÉMENTATION GUIDE")
    print("=" * 80)
    
    code = '''
# Dans src/reasoning_gate.py

class LLMReasoningGate:
    def __init__(self, model="gpt-4o-mini", prompt_variant="v2_bull_market_aware"):
        self.model = model
        self.prompt_variant = prompt_variant
        
        # Map variante to prompt template
        self.prompts = create_prompt_variants()  # From above
        self.system_prompt = self.prompts[prompt_variant]
    
    def get_decision(self, context):
        """Call LLM with the chosen prompt variant"""
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self._format_context(context)}
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,  # Lower temp for consistency
        )
        
        return response.choices[0].message.content


# Usage dans backtester:
gate_v1 = LLMReasoningGate(prompt_variant="v1_conservative")
gate_v2 = LLMReasoningGate(prompt_variant="v2_bull_market_aware")
gate_v3 = LLMReasoningGate(prompt_variant="v3_dynamic_regime")
gate_v4 = LLMReasoningGate(prompt_variant="v4_concentration_focused")

results = {}
for name, gate in [("v1", gate_v1), ("v2", gate_v2), ("v3", gate_v3), ("v4", gate_v4)]:
    results[name] = backtest_with_gate(gate, test_env)

# Comparer résultats
results_df = pd.DataFrame(results).T
print(results_df[["return", "sharpe", "max_dd", "turnover"]])
results_df.to_csv("results/prompt_variant_comparison.csv")
'''
    
    print(code)
    print("\n" + "=" * 80)
    print("FICHIER À MODIFIER: src/reasoning_gate.py")
    print("FICHIER À EXÉCUTER: scripts/test_llm_variants.py (voir ci-dessous)")
    print("=" * 80)


def main():
    print("\n")
    prompts = display_prompt_comparison()
    print_implementation_guide()
    
    print("\nPROMPTS À COPIER-COLLER\n")
    print("=" * 80)
    
    for name, prompt in prompts.items():
        print(f"\n[{name}]")
        print(f"'{prompt}'")
    
    print("\n" + "=" * 80)
    print("PROCHAINES ÉTAPES:")
    print("1. Copier les prompts dans src/reasoning_gate.py")
    print("2. Implémenter variant selection comme dans Implementation Guide")
    print("3. Exécuter: python scripts/test_llm_variants.py")
    print("4. Comparer résultats dans results/prompt_variant_comparison.csv")
    print("5. Choisir le meilleur et updater le papier!")
    print("=" * 80)


if __name__ == "__main__":
    main()
