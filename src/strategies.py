"""
strategies.py

Ce module regroupe les différentes stratégies d'allocation du projet ETF Momentum.

Chaque stratégie doit produire des poids de portefeuille exploitables
par le moteur de backtesting (backtest.py).

Stratégies prévues :
- Equal Weight : allocation équipondérée.
- Momentum : sélection des ETF selon leurs performances passées.
- Autres stratégies à définir collectivement.
"""

import pandas as pd


# ============================================================
# 1. PARAMÈTRES GÉNÉRAUX DES STRATÉGIES
# ============================================================

# Nombre d'ETF composant l'univers d'investissement.
# Dans notre projet, nous travaillons avec 10 ETF européens.
NUMBER_OF_ETFS = 10

# Fréquence de rééquilibrage des portefeuilles.
# Les poids cibles sont recalculés à chaque fin de mois.
REBALANCING_FREQUENCY = "M"

# Nom de la colonne contenant les dates dans les données ETF.
DATE_COLUMN = "Date"

# Nom de la colonne contenant les identifiants des ETF.
TICKER_COLUMN = "Ticker"


# ============================================================
# 2. STRATÉGIE EQUAL WEIGHT (ÉQUIPONDÉRÉE)
# ============================================================

def equal_weight_strategy(
    etf_data: pd.DataFrame,
    rebalancing_frequency: str = REBALANCING_FREQUENCY
) -> pd.DataFrame:
    """
    Construit les poids cibles d'un portefeuille équipondéré.

    Principe :
    Chaque ETF reçoit le même poids dans le portefeuille.

    Avec 10 ETF :
        Poids par ETF = 1 / 10 = 10 %

    Les poids sont recalculés à chaque fin de période de rebalancement.

    Paramètres
    ----------
    etf_data : pd.DataFrame
        Données historiques des ETF.
        Le DataFrame doit contenir au minimum les colonnes :
        - Date
        - Ticker

    rebalancing_frequency : str
        Fréquence de rebalancement.
        Par défaut : "ME" (fin de mois).

    Retour
    ------
    pd.DataFrame
        DataFrame contenant :
        - Date : date de rebalancement.
        - Une colonne par ETF contenant son poids cible.

    Exemple
    -------
    Pour 10 ETF, chaque ETF reçoit un poids de 0.10 (10 %).
    """

    # --------------------------------------------------------
    # Étape 1 : Vérification des données d'entrée
    # --------------------------------------------------------

    # Vérifier que les colonnes nécessaires sont présentes.
    required_columns = [DATE_COLUMN, TICKER_COLUMN]

    missing_columns = [
        column for column in required_columns
        if column not in etf_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes dans les données ETF : {missing_columns}"
        )

    # Vérifier que le DataFrame n'est pas vide.
    if etf_data.empty:
        raise ValueError("Les données ETF sont vides.")

    # --------------------------------------------------------
    # Étape 2 : Préparation des données
    # --------------------------------------------------------

    # Créer une copie pour ne pas modifier les données originales.
    data = etf_data.copy()

    # Convertir la colonne Date au format datetime.
    data[DATE_COLUMN] = pd.to_datetime(data[DATE_COLUMN])

    # Identifier les ETF présents dans les données.
    tickers = sorted(data[TICKER_COLUMN].dropna().unique())

    # Vérifier que les 10 ETF attendus sont présents.
    if len(tickers) != NUMBER_OF_ETFS:
        raise ValueError(
            f"Le portefeuille doit contenir {NUMBER_OF_ETFS} ETF, "
            f"mais {len(tickers)} ont été détectés : {tickers}"
        )

    # Vérifier qu'aucun couple Date-Ticker n'est dupliqué.
    if data.duplicated(subset=[DATE_COLUMN, TICKER_COLUMN]).any():
        raise ValueError(
            "Des observations dupliquées Date-Ticker ont été détectées."
        )

    # --------------------------------------------------------
    # Étape 3 : Identification des dates de rebalancement
    # --------------------------------------------------------

    # Trier les observations par date.
    data = data.sort_values(DATE_COLUMN)

    # Pour chaque mois, identifier la dernière date disponible
    # dans les données.
    rebalancing_dates = (
        data.groupby(data[DATE_COLUMN].dt.to_period(rebalancing_frequency))
        [DATE_COLUMN]
        .max()
        .sort_values()
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Étape 4 : Calcul des poids équipondérés
    # --------------------------------------------------------

    # Calculer le poids identique attribué à chaque ETF.
    equal_weight = 1.0 / len(tickers)

    # Créer un DataFrame contenant une ligne par date
    # de rebalancement et une colonne par ETF.
    weights = pd.DataFrame(
        equal_weight,
        index=rebalancing_dates,
        columns=tickers
    )

    # Ajouter la date comme colonne classique.
    weights.index.name = DATE_COLUMN
    weights = weights.reset_index()

    # --------------------------------------------------------
    # Étape 5 : Vérification des poids
    # --------------------------------------------------------

    # Vérifier que la somme des poids est égale à 100 %
    # à chaque date de rebalancement.
    weight_columns = tickers

    total_weights = weights[weight_columns].sum(axis=1)

    if not (total_weights.round(10) == 1.0).all():
        raise ValueError(
            "Erreur : la somme des poids n'est pas égale à 100 %."
        )

    # Retourner les poids cibles du portefeuille.
    return weights