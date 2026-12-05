"""
features.py

Ce module regroupe les fonctions de construction
des variables explicatives utilisées par les stratégies.
"""

import numpy as np
import pandas as pd

from .data import INVESTMENT_UNIVERSE


# ============================================================
# 1. PARAMÈTRES GÉNÉRAUX
# ============================================================

DATE_COLUMN = "Date"
TICKER_COLUMN = "Ticker"
PRICE_COLUMN = "Adj_Close"
REBALANCING_FREQUENCY = "M"
MOMENTUM_WINDOWS = (1, 3, 6, 12)

# ============================================================
# 2. CALENDRIER DE REBALANCEMENT
# ============================================================

def get_rebalancing_dates(
    etf_data: pd.DataFrame,
    rebalancing_frequency: str = "M"
) -> pd.Series:
    """Retourne la dernière date disponible de chaque période."""

    # Reprendre la convention de rebalancement de l'Equal Weight.
    dates = pd.to_datetime(etf_data[DATE_COLUMN])

    return (
        dates.groupby(dates.dt.to_period(rebalancing_frequency))
        .max()
        .sort_values()
        .reset_index(drop=True)
    )

# ============================================================
# 3. PRÉPARATION DES PRIX MENSUELS
# ============================================================

def get_monthly_prices(
    etf_data: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Retourne les prix ajustés mensuels et les dates associées."""

    data = etf_data[
        [DATE_COLUMN, TICKER_COLUMN, PRICE_COLUMN]
    ].copy()

    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])
    dates = get_rebalancing_dates(data)

    # Extraire les prix ajustés aux dates de rebalancement.
    prices = (
        data.loc[data[DATE_COLUMN].isin(dates)]
        .pivot(
            index=DATE_COLUMN,
            columns=TICKER_COLUMN,
            values=PRICE_COLUMN
        )
        .sort_index()
        .reindex(columns=sorted(INVESTMENT_UNIVERSE))
    )

    if prices.empty:
        raise ValueError("Aucun prix mensuel disponible.")

    # Conserver les dates effectives de rebalancement.
    periods = prices.index.to_period(REBALANCING_FREQUENCY)

    calendar_dates = pd.Series(
        prices.index, index=periods, name=DATE_COLUMN
    )

    prices.index = periods

    # Garantir que chaque décalage correspond à un mois réel.
    prices = prices.reindex(
        pd.period_range(
            periods.min(),
            periods.max(),
            freq=REBALANCING_FREQUENCY
        )
    )

    # Ne pas remplacer artificiellement les prix indisponibles.
    prices = prices.where(np.isfinite(prices) & prices.gt(0))

    return prices, calendar_dates

# ============================================================
# 4. CALCUL DES SCORES MOMENTUM
# ============================================================

def compute_momentum_scores(
    monthly_prices: pd.DataFrame,
    lookback: int
) -> pd.DataFrame:
    """Calcule les performances historiques sur k mois."""

    if lookback not in MOMENTUM_WINDOWS:
        raise ValueError("Fenêtre Momentum invalide.")

    # Calculer les rendements historiques sans anticipation.
    return monthly_prices / monthly_prices.shift(lookback) - 1

# ============================================================
# 5. CALCUL DES Z-SCORES
# ============================================================

def compute_z_scores(
    scores: pd.DataFrame
) -> pd.DataFrame:
    """Standardise les scores Momentum entre ETF à chaque date."""

    # Calculer la moyenne et l'écart-type transversaux.
    mean = scores.mean(axis=1)
    std = scores.std(axis=1, ddof=0)

    # Standardiser les scores.
    z_scores = scores.sub(mean, axis=0).div(
        std.replace(0, np.nan), axis=0
    )

    # En l'absence de dispersion, conserver un signal neutre.
    return z_scores.where(std.ne(0), 0.0, axis=0)

