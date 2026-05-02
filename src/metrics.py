from __future__ import annotations

import numpy as np
import pandas as pd


def max_drawdown(values: pd.Series) -> float:
    values = pd.Series(values).astype(float)
    running_max = values.cummax()
    drawdown = values / running_max - 1.0
    return float(drawdown.min())


def compute_performance_metrics(
    history: pd.DataFrame,
    value_col: str = "portfolio_value",
    return_col: str = "daily_return",
    periods_per_year: int = 252,
) -> dict:
    values = pd.Series(history[value_col]).astype(float)
    returns = pd.Series(history[return_col]).astype(float).replace([np.inf, -np.inf], np.nan).dropna()

    if len(values) < 2 or len(returns) < 2:
        return {}

    cumulative_return = values.iloc[-1] / values.iloc[0] - 1.0
    annualized_return = (1 + cumulative_return) ** (periods_per_year / len(returns)) - 1
    annualized_volatility = returns.std() * np.sqrt(periods_per_year)

    sharpe = None
    if annualized_volatility > 0:
        sharpe = float(annualized_return / annualized_volatility)

    downside = returns[returns < 0]
    sortino = None
    if len(downside) > 1 and downside.std() > 0:
        sortino = float(annualized_return / (downside.std() * np.sqrt(periods_per_year)))

    mdd = max_drawdown(values)
    calmar = None if mdd == 0 else float(annualized_return / abs(mdd))

    avg_turnover = float(history["turnover"].mean()) if "turnover" in history.columns else None
    n_trades = int((history["turnover"] > 1e-6).sum()) if "turnover" in history.columns else None

    critical_count = int(history["critical_decision"].fillna(False).sum()) if "critical_decision" in history.columns else 0
    gate_call_rate = float(critical_count / len(history)) if len(history) else 0.0

    lookahead_safe_rate = None
    if "lookahead_safe" in history.columns:
        lookahead_safe_rate = float(history["lookahead_safe"].fillna(True).mean())

    return {
        "cumulative_return": float(cumulative_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_volatility),
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "calmar_ratio": calmar,
        "max_drawdown": float(mdd),
        "mean_daily_return": float(returns.mean()),
        "std_daily_return": float(returns.std()),
        "average_turnover": avg_turnover,
        "number_of_trades": n_trades,
        "critical_decision_count": critical_count,
        "gate_call_rate": gate_call_rate,
        "lookahead_safe_rate": lookahead_safe_rate,
    }


def compare_strategies(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []

    for name, hist in histories.items():
        metrics = compute_performance_metrics(hist)
        metrics["strategy"] = name
        rows.append(metrics)

    return pd.DataFrame(rows).set_index("strategy")
