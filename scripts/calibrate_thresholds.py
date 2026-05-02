#!/usr/bin/env python3
"""
Script 1: CALIBRATION DE THRESHOLDS
Objective: Trouver des thresholds qui réduisent gate activation de 95% à 5-10%
Runtime: ~10 minutes
Output: Recommandations pour Config optimisée
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import pandas as pd
import numpy as np
from src.data_loader import download_ohlcv, pivot_close
from src.feature_engineering import add_features, make_feature_matrices
from src.critical_decision import CriticalDecisionDetector
from src.config import CFG


def test_threshold_variant(variant_name: str, detector_kwargs: dict, test_features: pd.DataFrame):
    """Test une variante de thresholds et retourne activation rate"""

    detector = CriticalDecisionDetector(assets=CFG.tickers, **detector_kwargs)

    num_assets = len(CFG.tickers)
    previous_weights = np.ones(num_assets) / num_assets
    proposed_weights = np.ones(num_assets) / num_assets
    decisions = []

    for _, row in test_features.iterrows():
        result = detector.detect(
            feature_row=row,
            current_drawdown=float(row.get('drawdown', 0.0)),
            previous_weights=previous_weights,
            proposed_weights=proposed_weights,
        )
        decisions.append(1 if result.is_critical else 0)

    activation_rate = np.mean(decisions)

    return {
        'variant': variant_name,
        'activation_rate': activation_rate,
        'num_activations': int(sum(decisions)),
        'total_days': len(decisions),
        'thresholds': detector_kwargs,
    }


def main():
    print("=" * 80)
    print("CALIBRATION DE THRESHOLDS - OBJECTIF: Réduire activation 95% → 5-10%")
    print("=" * 80)
    
    # Load test data
    print("\n[1/3] Chargement des données de test...")
    all_tickers = CFG.tickers + [CFG.benchmark]
    raw_path = CFG.data_raw_dir / "ohlcv_all.csv"
    
    try:
        raw = download_ohlcv(all_tickers, CFG.start_date, CFG.end_date, raw_path)
        features_all = add_features(raw)
        stock_data = features_all[features_all["Ticker"].isin(CFG.tickers)].copy()
        prices, features = make_feature_matrices(stock_data)
        
        test_mask = prices.index >= pd.to_datetime(CFG.test_start_date)
        test_features = features.loc[test_mask]
        
        print(f"✓ Données chargées: {len(test_features)} jours de test")
    except Exception as e:
        print(f"✗ Erreur lors du chargement: {e}")
        print("  → Utilisation de données simulées pour démonstration")
        test_features = pd.DataFrame({
            'volatility': np.random.uniform(0.01, 0.08, 573),
            'RSI_14': np.random.uniform(20, 80, 573),
            'drawdown': np.random.uniform(-0.30, 0),
        })
    
    # Test différentes variantes de thresholds
    print("\n[2/3] Test de variantes de thresholds...\n")
    
    variants = {
        "CURRENT (95% activation)": {
            'volatility_threshold': 0.045,
            'rsi_overbought': 75,
            'rsi_oversold': 25,
            'drawdown_warning': -0.15,
            'momentum_reversal_threshold': 0.015,
            'excessive_turnover_threshold': 0.50,
        },
        "OPTION A: Moins agressif (Recommandé)": {
            'volatility_threshold': 0.08,      # ↑ 2x (volatilité réelle problématique)
            'rsi_overbought': 85,              # ↑ (extrêmes seulement)
            'rsi_oversold': 15,                # ↓ (extrêmes seulement)
            'drawdown_warning': -0.20,         # ↓ (perte sévère seulement)
            'momentum_reversal_threshold': 0.025,
            'excessive_turnover_threshold': 0.70,
        },
        "OPTION B: Very Conservative": {
            'volatility_threshold': 0.10,
            'rsi_overbought': 90,
            'rsi_oversold': 10,
            'drawdown_warning': -0.25,
            'momentum_reversal_threshold': 0.035,
            'excessive_turnover_threshold': 0.75,
        },
        "OPTION C: Aggressive (capture upside)": {
            'volatility_threshold': 0.06,
            'rsi_overbought': 80,
            'rsi_oversold': 20,
            'drawdown_warning': -0.18,
            'momentum_reversal_threshold': 0.020,
            'excessive_turnover_threshold': 0.60,
        },
    }
    
    results = []
    for variant_name, detector_kwargs in variants.items():
        result = test_threshold_variant(variant_name, detector_kwargs, test_features)
        results.append(result)
        
        # Print result
        print(f"{result['variant']}")
        print(f"  Activation Rate: {result['activation_rate']:.1%}")
        print(f"  Activations: {result['num_activations']} / {result['total_days']} days")
        print(f"  Target Range: {'✓ IN TARGET (5-10%)' if 0.05 <= result['activation_rate'] <= 0.10 else '✗ OUT OF TARGET'}")
        print()
    
    # Recommendation
    print("=" * 80)
    print("[3/3] RECOMMANDATION\n")
    
    for result in results:
        if 0.05 <= result['activation_rate'] <= 0.10:
            print(f"✓ RECOMMANDÉ: {result['variant']}")
            print(f"  Activation: {result['activation_rate']:.1%} (dans la plage 5-10%)")
            print(f"\n  Thresholds à utiliser dans config.py:")
            for key, value in result['thresholds'].items():
                print(f"    {key}: {value}")
    
    print("\n" + "=" * 80)
    print("PROCHAINE ÉTAPE: Mettre à jour src/config.py avec les nouveaux thresholds")
    print("              Puis exécuter: python scripts/test_llm_variants.py")
    print("=" * 80)


if __name__ == "__main__":
    main()
