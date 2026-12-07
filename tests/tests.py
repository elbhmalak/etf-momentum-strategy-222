"""
test_strategies.py

Tests fonctionnels des stratégies d'allocation
sur les données historiques des ETF.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies import (
    equal_weight_strategy,
    classical_momentum_strategy,
    dynamic_momentum_strategy
)


# ============================================================
# 1. CHARGEMENT DES DONNÉES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

data = pd.read_csv(
    PROJECT_ROOT / "data/raw/etf_prices_daily.csv",
    parse_dates=["Date"]
)


# ============================================================
# 2. EXÉCUTION DES STRATÉGIES
# ============================================================

strategies = {
    "Equal Weight": equal_weight_strategy(data),
    "Momentum classique": classical_momentum_strategy(data),
    "Momentum dynamique": dynamic_momentum_strategy(data)
}


# ============================================================
# 3. VÉRIFICATION DES PONDÉRATIONS
# ============================================================

for name, weights in strategies.items():

    allocations = weights.drop(columns="Date")

    # Vérifier la validité des pondérations.
    assert np.isfinite(allocations.to_numpy()).all()

    # Vérifier l'absence de positions vendeuses.
    assert allocations.ge(0).all().all()

    # Vérifier que le portefeuille est entièrement investi.
    assert np.allclose(allocations.sum(axis=1), 1.0)

    print(f"\n--- {name} ---")
    print("Dimensions :", weights.shape)
    print("Première date :", weights["Date"].min())
    print("Dernière date :", weights["Date"].max())
    print(weights.tail(3).to_string(index=False))
    print("Tests validés.")

    # 4. VALIDATION DES PARAMÈTRES MOMENTUM

for lookback in [1, 3, 6, 12]:
    for lam in [0, 0.25, 0.5, 1]:

        weights = dynamic_momentum_strategy(
            data,
            lookback=lookback,
            lambda_value=lam
        )

        allocations = weights.drop(columns="Date")

        assert np.isfinite(allocations.to_numpy()).all()
        assert allocations.ge(0).all().all()
        assert np.allclose(allocations.sum(axis=1), 1.0)

        if lam == 0:
            assert np.allclose(
                allocations, 1 / allocations.shape[1]
            )

        print(f"Momentum {lookback}M | λ = {lam} : OK")