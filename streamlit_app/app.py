from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.config import CFG
from src.critical_decision import CriticalDecisionDetector
from src.data_loader import download_ohlcv, load_ohlcv, pivot_close
from src.feature_engineering import add_features, make_feature_matrices
from src.reasoning_gate import LLMReasoningGate
from src.utils import normalize_weights


st.set_page_config(
    page_title="LLM-Gated FinRL Trading Agent",
    page_icon="📈",
    layout="wide",
)


def inject_css() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {padding-top: 1.5rem;}
        .metric-card {
            background: #ffffff;
            border: 1px solid #e8e8e8;
            border-radius: 18px;
            padding: 18px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.04);
        }
        .small-muted {color: #6b7280; font-size: 0.9rem;}
        .risk-high {color: #b91c1c; font-weight: 700;}
        .risk-medium {color: #b45309; font-weight: 700;}
        .risk-low {color: #047857; font-weight: 700;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def file_exists(path: Path) -> bool:
    return path.exists() and path.is_file()


@st.cache_data(show_spinner=False)
def read_csv_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def load_metrics() -> pd.DataFrame | None:
    path = CFG.metrics_dir / "strategy_comparison.csv"
    if not file_exists(path):
        return None
    return pd.read_csv(path)


def load_trade_logs() -> dict[str, pd.DataFrame]:
    logs = {}
    for path in CFG.trade_logs_dir.glob("*.csv"):
        logs[path.stem] = pd.read_csv(path)
    return logs


def run_command(command: list[str]) -> tuple[int, str]:
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    output_lines = []
    placeholder = st.empty()
    for line in process.stdout:
        output_lines.append(line)
        placeholder.code("".join(output_lines[-40:]))
    process.wait()
    return process.returncode, "".join(output_lines)


def get_api_key_from_ui() -> str:
    api_key = st.session_state.get("openai_api_key", "")
    if not api_key:
        api_key = os.getenv("OPENAI_API_KEY", "")
    return api_key.strip()


def overview_page() -> None:
    st.title("📈 LLM-Gated FinRL Trading Agent")
    st.caption("Interface de test et visualisation pour le projet IA dans la finance")

    st.markdown(
        """
        Ce dashboard permet de tester le projet de bout en bout :

        - téléchargement des données de marché ;
        - création des indicateurs techniques ;
        - entraînement PPO ;
        - backtesting PPO baseline ;
        - backtesting PPO + critical LLM reasoning gate ;
        - visualisation des métriques, drawdowns, logs et décisions critiques.
        """
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Assets", len(CFG.tickers))
    col2.metric("Benchmark", CFG.benchmark)
    col3.metric("Train end", CFG.train_end_date)
    col4.metric("Test start", CFG.test_start_date)

    st.subheader("Architecture")
    st.code(
        """
Market data at t
   ↓
Point-in-time technical indicators
   ↓
PPO agent proposes portfolio weights
   ↓
Critical decision detector
   ↓
If critical: OpenAI / fallback reasoning gate
If not critical: PPO action directly executed
   ↓
Backtest metrics + auditable logs
        """.strip()
    )

    st.info(
        "Le gate ne doit pas être appelé à chaque jour de trading. Il est déclenché uniquement lorsque la décision est critique."
    )


def settings_page() -> None:
    st.title("⚙️ Configuration")

    st.subheader("Univers de trading")
    st.write("Tickers :", ", ".join(CFG.tickers))
    st.write("Benchmark :", CFG.benchmark)

    st.subheader("OpenAI API")
    st.markdown(
        "Tu peux entrer ta clé ici pour tester le reasoning gate OpenAI. Elle reste dans la session Streamlit et n’est pas écrite dans le projet."
    )
    api_key = st.text_input(
        "OPENAI_API_KEY",
        type="password",
        value=st.session_state.get("openai_api_key", ""),
        placeholder="sk-...",
    )
    if api_key:
        st.session_state["openai_api_key"] = api_key
        os.environ["OPENAI_API_KEY"] = api_key

    model = st.text_input(
        "OPENAI_MODEL",
        value=st.session_state.get("openai_model", os.getenv("OPENAI_MODEL", "gpt-4o-mini")),
    )
    st.session_state["openai_model"] = model
    os.environ["OPENAI_MODEL"] = model

    use_api = st.toggle(
        "Utiliser OpenAI dans le test manuel du gate",
        value=st.session_state.get("use_openai_gate", False),
    )
    st.session_state["use_openai_gate"] = use_api

    st.warning(
        "Pour les backtests longs, évite d’activer l’API OpenAI au début : chaque décision critique peut déclencher un appel API."
    )

    st.subheader("Seuils du critical detector")
    st.write(
        pd.DataFrame(
            {
                "Paramètre": [
                    "volatility_threshold",
                    "rsi_overbought",
                    "rsi_oversold",
                    "drawdown_warning",
                    "momentum_reversal_threshold",
                    "excessive_turnover_threshold",
                ],
                "Valeur": [
                    CFG.volatility_threshold,
                    CFG.rsi_overbought,
                    CFG.rsi_oversold,
                    CFG.drawdown_warning,
                    CFG.momentum_reversal_threshold,
                    CFG.excessive_turnover_threshold,
                ],
            }
        )
    )


def pipeline_page() -> None:
    st.title("🚀 Lancer le pipeline")

    st.markdown(
        """
        Cette page lance le pipeline complet :
        téléchargement des données, feature engineering, entraînement PPO, backtesting, métriques et figures.
        """
    )

    timesteps = st.slider(
        "Nombre de timesteps PPO",
        min_value=1_000,
        max_value=100_000,
        value=10_000,
        step=1_000,
        help="Pour un test rapide, commence avec 5 000 ou 10 000.",
    )

    use_openai_backtest = st.toggle(
        "Utiliser OpenAI pendant le backtest",
        value=False,
        help="Attention : peut générer plusieurs appels API si beaucoup de décisions critiques sont détectées.",
    )

    if st.button("▶️ Exécuter le pipeline complet", type="primary"):
        command = [
            sys.executable,
            "scripts/run_pipeline.py",
            "--timesteps",
            str(timesteps),
        ]
        if use_openai_backtest:
            command += ["--use-openai-gate", "--openai-model", st.session_state.get("openai_model", "gpt-4o-mini")]

        with st.spinner("Pipeline en cours d’exécution..."):
            code, output = run_command(command)

        if code == 0:
            st.success("Pipeline terminé avec succès.")
        else:
            st.error("Le pipeline a échoué. Consulte les logs ci-dessus.")


def dashboard_page() -> None:
    st.title("📊 Dashboard des résultats")

    metrics = load_metrics()
    if metrics is None:
        st.warning("Aucune métrique trouvée. Lance d’abord le pipeline.")
        return

    st.subheader("Comparaison des stratégies")
    st.dataframe(metrics, use_container_width=True)

    if "strategy" in metrics.columns:
        strategy_col = "strategy"
    else:
        strategy_col = metrics.columns[0]

    col1, col2, col3 = st.columns(3)
    if "sharpe_ratio" in metrics.columns:
        valid_sharpe = metrics["sharpe_ratio"].dropna().astype(float)
        if not valid_sharpe.empty:
            best_sharpe = metrics.loc[valid_sharpe.idxmax()]
            col1.metric("Meilleur Sharpe", best_sharpe[strategy_col], f"{best_sharpe['sharpe_ratio']:.3f}")
    if "max_drawdown" in metrics.columns:
        valid_dd = metrics["max_drawdown"].dropna().astype(float)
        if not valid_dd.empty:
            best_dd = metrics.loc[valid_dd.idxmax()]
            col2.metric("Drawdown le moins négatif", best_dd[strategy_col], f"{best_dd['max_drawdown']:.2%}")
    if "lookahead_safe_rate" in metrics.columns:
        col3.metric("Look-ahead safety min.", f"{metrics['lookahead_safe_rate'].min():.1%}")

    fig1 = CFG.figures_dir / "equity_curves.png"
    fig2 = CFG.figures_dir / "drawdowns.png"

    c1, c2 = st.columns(2)
    if fig1.exists():
        c1.image(str(fig1), caption="Equity curves")
    if fig2.exists():
        c2.image(str(fig2), caption="Drawdowns")


def logs_page() -> None:
    st.title("🧾 Logs du reasoning gate")

    logs = load_trade_logs()
    if not logs:
        st.warning("Aucun log trouvé. Lance d’abord le pipeline.")
        return

    selected = st.selectbox("Choisir un fichier de logs", list(logs.keys()))
    df = logs[selected]

    st.dataframe(df, use_container_width=True)

    if "critical_decision" in df.columns:
        critical_df = df[df["critical_decision"].fillna(False) == True]
        st.subheader("Décisions critiques détectées")
        st.metric("Nombre de décisions critiques", len(critical_df))

        if not critical_df.empty:
            cols = [
                c for c in [
                    "date",
                    "decision_date",
                    "feature_date",
                    "trigger_reason",
                    "gate_risk_level",
                    "gate_approved",
                    "gate_explanation",
                    "lookahead_safe",
                ]
                if c in critical_df.columns
            ]
            st.dataframe(critical_df[cols], use_container_width=True)

            st.download_button(
                "Télécharger les décisions critiques",
                critical_df.to_csv(index=False).encode("utf-8"),
                file_name="critical_decisions.csv",
                mime="text/csv",
            )


def manual_gate_lab_page() -> None:
    st.title("🧠 Test manuel du Critical Reasoning Gate")

    st.markdown(
        """
        Cette page permet de simuler une décision PPO et de voir si le détecteur considère la décision comme critique.
        Si c’est critique, tu peux tester la réponse du gate OpenAI ou du fallback rule-based.
        """
    )

    n = len(CFG.tickers)

    st.subheader("1. Poids proposés par PPO")
    cols = st.columns(len(CFG.tickers))
    proposed = []
    for col, asset in zip(cols, CFG.tickers):
        proposed.append(col.number_input(asset, min_value=0.0, max_value=1.0, value=1.0 / n, step=0.01))
    proposed = normalize_weights(np.array(proposed))

    st.write("Poids normalisés proposés :")
    st.json({asset: round(float(w), 4) for asset, w in zip(CFG.tickers, proposed)})

    st.subheader("2. État du portefeuille")
    current_drawdown = st.slider("Current drawdown", min_value=-0.50, max_value=0.0, value=-0.12, step=0.01)

    st.subheader("3. Snapshot marché simplifié")
    rows = []
    for asset in CFG.tickers:
        with st.expander(asset, expanded=False):
            rsi = st.slider(f"{asset} RSI", 0.0, 100.0, 80.0 if asset == "NVDA" else 50.0, 1.0)
            vol = st.slider(f"{asset} Volatility 20d", 0.0, 0.15, 0.05 if asset == "NVDA" else 0.02, 0.005)
            ret5 = st.slider(f"{asset} Return 5d", -0.20, 0.20, 0.04 if asset == "NVDA" else 0.0, 0.005)
            macd_hist = st.slider(f"{asset} MACD hist", -5.0, 5.0, -0.5 if asset == "NVDA" else 0.1, 0.1)
            macd_change = st.slider(f"{asset} MACD hist change", -2.0, 2.0, -0.2 if asset == "NVDA" else 0.1, 0.1)
            sma_gap = st.slider(f"{asset} SMA gap 20/50", -0.20, 0.20, -0.03 if asset == "NVDA" else 0.01, 0.005)

        rows.append(
            {
                f"{asset}_rsi_14": rsi,
                f"{asset}_volatility_20d": vol,
                f"{asset}_return_5d": ret5,
                f"{asset}_macd_hist": macd_hist,
                f"{asset}_macd_hist_change": macd_change,
                f"{asset}_sma_gap_20_50": sma_gap,
                f"{asset}_return_1d": ret5 / 5,
                f"{asset}_cci_20": 0.0,
                f"{asset}_adx_14": 25.0,
            }
        )

    feature_dict = {}
    for row in rows:
        feature_dict.update(row)
    feature_row = pd.Series(feature_dict)

    previous_weights = np.ones(n) / n

    detector = CriticalDecisionDetector(CFG.tickers)
    result = detector.detect(
        feature_row=feature_row,
        current_drawdown=current_drawdown,
        previous_weights=previous_weights,
        proposed_weights=proposed,
    )

    st.subheader("4. Résultat du Critical Detector")
    if result.is_critical:
        st.error("Décision critique détectée")
    else:
        st.success("Décision non critique")
    st.write(result.reason_text())

    use_openai = st.session_state.get("use_openai_gate", False)
    api_key = get_api_key_from_ui()

    if st.button("Tester le reasoning gate", type="primary"):
        gate = LLMReasoningGate(
            assets=CFG.tickers,
            openai_api_key=api_key,
            openai_model=st.session_state.get("openai_model", "gpt-4o-mini"),
            use_openai=bool(use_openai and api_key),
        )
        decision = gate.apply(
            proposed_weights=proposed,
            feature_row=feature_row,
            current_drawdown=current_drawdown,
            trigger_reasons=result.reason_text(),
        )

        st.subheader("Décision du gate")
        st.write("API utilisée :", decision.used_api)
        st.write("Approved :", decision.approved)
        st.write("Risk level :", decision.risk_level)
        st.write("Explanation :", decision.explanation)
        st.json({asset: round(float(w), 4) for asset, w in zip(CFG.tickers, decision.adjusted_weights)})


def realtime_snapshot_page() -> None:
    st.title("⏱️ Snapshot marché quasi temps réel")

    st.markdown(
        """
        Cette page récupère les données récentes via Yahoo Finance et teste le critical detector sur le dernier jour disponible.
        Ce n’est pas du trading live réel, mais une simulation de décision sur le dernier snapshot accessible.
        """
    )

    period_days = st.slider("Historique à télécharger en jours", min_value=60, max_value=365, value=180, step=30)

    if st.button("Actualiser le snapshot marché", type="primary"):
        import datetime as dt

        end = dt.date.today()
        start = end - dt.timedelta(days=period_days)

        raw = download_ohlcv(CFG.tickers, str(start), str(end), None)
        features_all = add_features(raw)
        prices, features = make_feature_matrices(features_all)

        latest_date = features.index[-1]
        latest_features = features.iloc[-1]

        st.success(f"Snapshot chargé : {latest_date.date()}")

        proposed = np.ones(len(CFG.tickers)) / len(CFG.tickers)
        previous = proposed.copy()
        current_drawdown = 0.0

        detector = CriticalDecisionDetector(CFG.tickers)
        result = detector.detect(
            feature_row=latest_features,
            current_drawdown=current_drawdown,
            previous_weights=previous,
            proposed_weights=proposed,
        )

        st.subheader("Critical detector")
        st.write("Critique :", result.is_critical)
        st.write(result.reason_text())

        snapshot_table = []
        for asset in CFG.tickers:
            snapshot_table.append(
                {
                    "asset": asset,
                    "rsi_14": latest_features.get(f"{asset}_rsi_14", 0.0),
                    "volatility_20d": latest_features.get(f"{asset}_volatility_20d", 0.0),
                    "return_5d": latest_features.get(f"{asset}_return_5d", 0.0),
                    "macd_hist": latest_features.get(f"{asset}_macd_hist", 0.0),
                    "sma_gap_20_50": latest_features.get(f"{asset}_sma_gap_20_50", 0.0),
                }
            )

        st.dataframe(pd.DataFrame(snapshot_table), use_container_width=True)


def main() -> None:
    inject_css()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Page",
        [
            "Vue d’ensemble",
            "Configuration",
            "Lancer le pipeline",
            "Dashboard résultats",
            "Logs reasoning gate",
            "Test manuel du gate",
            "Snapshot marché",
        ],
    )

    st.sidebar.divider()
    st.sidebar.caption("Projet : LLM-Gated FinRL")
    st.sidebar.caption("Usage : recherche / éducation, pas conseil financier.")

    if page == "Vue d’ensemble":
        overview_page()
    elif page == "Configuration":
        settings_page()
    elif page == "Lancer le pipeline":
        pipeline_page()
    elif page == "Dashboard résultats":
        dashboard_page()
    elif page == "Logs reasoning gate":
        logs_page()
    elif page == "Test manuel du gate":
        manual_gate_lab_page()
    elif page == "Snapshot marché":
        realtime_snapshot_page()


if __name__ == "__main__":
    main()
