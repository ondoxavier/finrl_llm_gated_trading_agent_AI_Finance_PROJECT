# LLM-Gated FinRL Trading Agent V3

**FinRL-DeepSeek: A Critical Reasoning-Gated Reinforcement Learning Framework for Risk-Aware Trading of High-Tech Portfolios**

This repository contains a reproducible AI in Finance research project.

The project studies whether a **reasoning gate** can improve the robustness, risk-awareness, and explainability of a reinforcement learning trading agent.

Unlike a simple sentiment-analysis system, this project does not ask an LLM to directly predict the market.  
Instead, a PPO trading agent proposes a portfolio action, and a reasoning layer intervenes **only when the decision is critical**.

## Core Research Idea

```text
Market data at time t
        ↓
Technical indicators computed only from past and current data
        ↓
PPO agent proposes portfolio weights
        ↓
Critical decision detector
        ↓
If not critical: execute PPO action
If critical: reasoning gate validates or adjusts action
        ↓
Backtest result and auditable decision log
```

## What Makes V2 Stronger

This V2 adds two major research improvements:

### 1. Critical Decision Triggering

The reasoning gate is not called at every step.  
It is triggered only when at least one of the following conditions is detected:

- high volatility
- extreme RSI
- large portfolio drawdown
- momentum reversal
- disagreement between technical indicators
- excessive turnover proposed by PPO

This design makes the method more realistic, cheaper to run with an API, and scientifically clearer.

### 2. Look-Ahead Bias Protection

The backtest explicitly logs and checks that the reasoning gate receives only point-in-time information.

At each trading step `t`, the gate receives:

- features available at date `t`
- portfolio drawdown up to date `t`
- current proposed PPO weights
- previous portfolio weights

The gate never receives:

- future returns
- future prices
- future benchmark performance
- test-period summary metrics

## Portfolio

Assets:

- NVDA
- AAPL
- MSFT
- GOOGL
- AMZN
- META
- TSLA

Benchmark:

- QQQ

## Project Structure

```text
finrl_deepseek_trading_agent_v2/
│
├── README.md
├── requirements.txt
├── environment.yml
├── .env.example
├── .gitignore
│
├── paper/
│   ├── main.tex
│   ├── references.bib
│   └── figures/
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_train_finrl_ppo.ipynb
│   ├── 04_critical_reasoning_gate.ipynb
│   ├── 05_backtesting_and_evaluation.ipynb
│   └── 06_results_visualization.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── trading_env.py
│   ├── critical_decision.py
│   ├── deepseek_gate.py
│   ├── train_agent.py
│   ├── backtester.py
│   ├── metrics.py
│   ├── plots.py
│   ├── lookahead.py
│   └── utils.py
│
├── scripts/
│   ├── run_pipeline.py
│   └── validate_outputs.py
│
├── tests/
│   └── test_lookahead.py
│
├── data/
├── models/
├── results/
└── reviews/
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Optional DeepSeek Configuration

Copy the environment file:

```bash
cp .env.example .env
```

Then configure:

```bash
DEEPSEEK_API_KEY=your_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-reasoner
```

If no API key is provided, the project automatically uses a deterministic rule-based reasoning gate.  
This keeps the project reproducible for GitHub, OpenReview, HAL, and classroom evaluation.

## Run the Full Pipeline

```bash
python scripts/run_pipeline.py
```

The script will:

1. download market data
2. compute technical indicators
3. train PPO
4. run PPO baseline backtest
5. run PPO + critical reasoning gate backtest
6. compare against QQQ and equal-weight baselines
7. save metrics, figures, and logs

## Outputs

After running the pipeline:

```text
results/
├── metrics/
│   ├── strategy_comparison.csv
│   └── strategy_comparison.json
├── figures/
│   ├── equity_curves.png
│   ├── drawdowns.png
│   ├── sharpe_ratio.png
│   └── max_drawdown.png
└── trade_logs/
    ├── ppo_baseline.csv
    ├── ppo_plus_reasoning_gate.csv
    ├── qqq_buy_and_hold.csv
    └── equal_weight_mag7.csv
```

## Reproducibility and Research Warning

This project is for research and educational purposes only.  
It is not financial advice.

Backtesting results do not guarantee future performance.

## Suggested Paper Title

**FinRL-DeepSeek: A Critical Reasoning-Gated Reinforcement Learning Framework for Risk-Aware Trading of High-Tech Portfolios**


## Streamlit Interface

V3 includes a Streamlit dashboard to test and visualize the project.

Run:

```bash
streamlit run streamlit_app/app.py
```

The interface includes:

- project overview;
- OpenAI API configuration;
- full pipeline launcher;
- strategy dashboard;
- reasoning gate logs;
- manual critical-decision lab;
- latest market snapshot test.

### OpenAI / ChatGPT API

The project now supports an OpenAI reasoning gate.

In `.env`:

```bash
OPENAI_API_KEY=your_api_key
OPENAI_MODEL=gpt-4o-mini
USE_OPENAI_GATE=false
```

Recommended workflow:

1. Run the backtest first with the fallback gate.
2. Use the Streamlit manual gate lab to test OpenAI on selected critical decisions.
3. Activate OpenAI during backtesting only if you accept API costs.

The project uses strict JSON outputs for the gate decision:

```json
{
  "approved": true,
  "risk_level": "medium",
  "adjusted_weights": {
    "NVDA": 0.16,
    "AAPL": 0.14,
    "MSFT": 0.15,
    "GOOGL": 0.14,
    "AMZN": 0.14,
    "META": 0.13,
    "TSLA": 0.14
  },
  "rationale": "Concise explanation"
}
```
