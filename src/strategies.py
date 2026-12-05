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

import numpy as np
import pandas as pd

from .data import (
    INVESTMENT_UNIVERSE,
    BACKTEST_TARGET_START_DATE
)

from .features import (
    DATE_COLUMN,
    TICKER_COLUMN,
    REBALANCING_FREQUENCY,
    get_rebalancing_dates,
    get_monthly_prices,
    compute_momentum_scores,
    compute_z_scores
)

# ============================================================
# 1. PARAMÈTRES GÉNÉRAUX DES STRATÉGIES
# ============================================================

# Nombre d'ETF composant l'univers d'investissement.
# Dans notre projet, nous travaillons avec 10 ETF européens.
NUMBER_OF_ETFS = len(INVESTMENT_UNIVERSE) 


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
        Par défaut : "M" (fin de mois).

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

    # Utiliser le calendrier commun aux stratégies.
    rebalancing_dates = get_rebalancing_dates(
    data,
    rebalancing_frequency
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

# ============================================================
# 3. FONCTIONS COMMUNES AUX STRATÉGIES MOMENTUM
# ============================================================

def _prepare_momentum_signals(
    etf_data: pd.DataFrame,
    lookback: int
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prépare les signaux Momentum et les dates de rebalancement.

    Le Momentum est calculé sur l'ensemble de l'historique
    disponible avant de restreindre les signaux à la période
    de backtesting.

    Paramètres
    ----------
    etf_data : pd.DataFrame
        Données historiques des ETF.

    lookback : int
        Fenêtre de calcul du Momentum en mois.

    Retour
    ------
    tuple[pd.DataFrame, pd.Series]
        Scores Momentum et dates de rebalancement associées.
    """

    # --------------------------------------------------------
    # Étape 1 : Récupération des prix mensuels
    # --------------------------------------------------------

    # Récupérer les prix ajustés mensuels des ETF
    # ainsi que les dates effectives de rebalancement.
    monthly_prices, calendar_dates = get_monthly_prices(
        etf_data
    )

    # --------------------------------------------------------
    # Étape 2 : Calcul des scores Momentum
    # --------------------------------------------------------

    # Calculer le Momentum sur la fenêtre historique choisie.
    momentum_scores = compute_momentum_scores(
        monthly_prices,
        lookback
    )

    # --------------------------------------------------------
    # Étape 3 : Définition de la période d'investissement
    # --------------------------------------------------------

    # Utiliser le mois précédant le début du backtesting
    # pour construire le portefeuille initial.
    first_signal_month = pd.Period(
        BACKTEST_TARGET_START_DATE,
        freq=REBALANCING_FREQUENCY
    ) - 1

    # Vérifier que le premier mois de calcul est disponible.
    if first_signal_month not in momentum_scores.index:
        raise ValueError(
            "Le premier mois de calcul du Momentum "
            "n'est pas disponible."
        )

    # Conserver uniquement les signaux nécessaires
    # à la construction des portefeuilles.
    momentum_scores = momentum_scores.loc[
        first_signal_month:
    ]

    # --------------------------------------------------------
    # Étape 4 : Vérification des signaux
    # --------------------------------------------------------

    # Vérifier que les scores Momentum sont disponibles
    # pour l'ensemble des ETF à chaque date.
    if not np.isfinite(momentum_scores.to_numpy()).all():
        raise ValueError(
            "Des scores Momentum manquants ou invalides "
            "ont été détectés."
        )

    # Vérifier que chaque signal possède une date
    # effective de rebalancement.
    if calendar_dates.reindex(
        momentum_scores.index
    ).isna().any():
        raise ValueError(
            "Des dates de rebalancement sont manquantes."
        )

    return momentum_scores, calendar_dates


def _format_momentum_weights(
    weights: pd.DataFrame,
    calendar_dates: pd.Series
) -> pd.DataFrame:
    """
    Structure les pondérations des stratégies Momentum
    selon le même format que la stratégie Equal Weight.

    Paramètres
    ----------
    weights : pd.DataFrame
        Pondérations calculées pour chaque ETF.

    calendar_dates : pd.Series
        Dates effectives de rebalancement.

    Retour
    ------
    pd.DataFrame
        DataFrame contenant les dates de rebalancement
        et les poids cibles de chaque ETF.
    """

    # --------------------------------------------------------
    # Étape 1 : Structuration des pondérations
    # --------------------------------------------------------

    # Conserver le même ordre alphabétique des tickers
    # que dans la stratégie Equal Weight.
    tickers = sorted(INVESTMENT_UNIVERSE)

    result = weights.loc[:, tickers].copy()

    # Remplacer les périodes mensuelles par les dates
    # effectives de rebalancement.
    result.index = pd.DatetimeIndex(
        calendar_dates.loc[result.index].to_numpy(),
        name=DATE_COLUMN
    )

    # --------------------------------------------------------
    # Étape 2 : Vérification des pondérations
    # --------------------------------------------------------

    # Vérifier que toutes les pondérations sont valides.
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError(
            "Des pondérations invalides ont été détectées."
        )

    # Vérifier le respect de la contrainte long-only.
    if (result < 0).any().any():
        raise ValueError(
            "Des pondérations négatives ont été détectées."
        )

    # Vérifier que le portefeuille est entièrement investi.
    if not np.allclose(result.sum(axis=1), 1.0):
        raise ValueError(
            "La somme des pondérations n'est pas égale à 100 %."
        )

    # --------------------------------------------------------
    # Étape 3 : Format final
    # --------------------------------------------------------

    # Ajouter la date comme colonne classique,
    # conformément au format de la stratégie Equal Weight.
    return result.reset_index()

# ============================================================
# 4. STRATÉGIE MOMENTUM CLASSIQUE
# ============================================================

def classical_momentum_strategy(
    etf_data: pd.DataFrame,
    lookback: int = 12,
    top_n: int = NUMBER_OF_ETFS
) -> pd.DataFrame:
    """
    Construit les poids cibles d'un portefeuille
    selon une stratégie Momentum classique.

    Principe :
    Les ETF sont classés selon leurs performances historiques.
    Les ETF les mieux classés reçoivent une pondération identique.

    Paramètres
    ----------
    etf_data : pd.DataFrame
        Données historiques des ETF.

    lookback : int
        Fenêtre de calcul du Momentum en mois.
        Valeurs possibles : 1, 3, 6 et 12.
        Par défaut : 12 mois.

    top_n : int
        Nombre d'ETF sélectionnés dans le portefeuille.
        Par défaut : l'ensemble des 10 ETF.

    Retour
    ------
    pd.DataFrame
        DataFrame contenant :
        - Date : date de rebalancement.
        - Une colonne par ETF contenant son poids cible.
    """

    # --------------------------------------------------------
    # Étape 1 : Vérification des paramètres
    # --------------------------------------------------------

    # Vérifier que le nombre d'ETF sélectionnés
    # est compatible avec l'univers d'investissement.
    if (
        not isinstance(top_n, int)
        or not 1 <= top_n <= NUMBER_OF_ETFS
    ):
        raise ValueError(
            "Le nombre d'ETF sélectionnés est invalide."
        )

    # --------------------------------------------------------
    # Étape 2 : Préparation des scores Momentum
    # --------------------------------------------------------

    # Récupérer les scores Momentum et les dates
    # de rebalancement associées.
    momentum_scores, calendar_dates = (
        _prepare_momentum_signals(
            etf_data,
            lookback
        )
    )

    # --------------------------------------------------------
    # Étape 3 : Classement des ETF
    # --------------------------------------------------------

    # Classer les ETF de la meilleure à la moins bonne
    # performance historique à chaque date.
    momentum_ranks = momentum_scores.rank(
        axis=1,
        ascending=False,
        method="first"
    )

    # --------------------------------------------------------
    # Étape 4 : Calcul des pondérations
    # --------------------------------------------------------

    # Attribuer une pondération identique aux ETF sélectionnés.
    # Les ETF non sélectionnés reçoivent un poids nul.
    weights = (
        momentum_ranks.le(top_n).astype(float)
        / top_n
    )

    # Avec 10 ETF sélectionnés sur 10, cette stratégie
    # correspond à une allocation Equal Weight.

    # --------------------------------------------------------
    # Étape 5 : Format et vérification des pondérations
    # --------------------------------------------------------

    # Retourner les poids cibles selon le format commun
    # aux différentes stratégies du projet.
    return _format_momentum_weights(
        weights,
        calendar_dates
    )

# ============================================================
# 5. STRATÉGIE MOMENTUM DYNAMIQUE PAR Z-SCORE
# ============================================================

def dynamic_momentum_strategy(
    etf_data: pd.DataFrame,
    lookback: int = 12,
    lambda_value: float = 0.5
) -> pd.DataFrame:
    """
    Construit les poids cibles d'un portefeuille
    selon une stratégie Momentum dynamique par Z-score.

    Principe :
    Les pondérations sont ajustées autour d'une allocation
    équipondérée en fonction de l'intensité relative
    du signal Momentum de chaque ETF.

    Formule :
        Poids brut = (1 / N) * (1 + lambda * Z-score)

    Paramètres
    ----------
    etf_data : pd.DataFrame
        Données historiques des ETF.

    lookback : int
        Fenêtre de calcul du Momentum en mois.
        Valeurs possibles : 1, 3, 6 et 12.
        Par défaut : 12 mois.

    lambda_value : float
        Coefficient de sensibilité des pondérations
        aux scores Momentum.
        Par défaut : 0.5.

        Lorsque lambda = 0, la stratégie correspond
        à une allocation Equal Weight.

    Retour
    ------
    pd.DataFrame
        DataFrame contenant :
        - Date : date de rebalancement.
        - Une colonne par ETF contenant son poids cible.
    """

    # --------------------------------------------------------
    # Étape 1 : Vérification des paramètres
    # --------------------------------------------------------

    # Vérifier que le coefficient lambda est fini et positif
    # ou nul.
    if not np.isfinite(lambda_value) or lambda_value < 0:
        raise ValueError(
            "Le coefficient lambda doit être fini "
            "et positif ou nul."
        )

    # --------------------------------------------------------
    # Étape 2 : Préparation des scores Momentum
    # --------------------------------------------------------

    # Récupérer les scores Momentum et les dates
    # de rebalancement associées.
    momentum_scores, calendar_dates = (
        _prepare_momentum_signals(
            etf_data,
            lookback
        )
    )

    # --------------------------------------------------------
    # Étape 3 : Standardisation des scores Momentum
    # --------------------------------------------------------

    # Calculer les Z-scores de manière transversale,
    # en comparant les ETF entre eux à chaque date.
    z_scores = compute_z_scores(momentum_scores)

    # --------------------------------------------------------
    # Étape 4 : Calcul des pondérations brutes
    # --------------------------------------------------------

    # Définir la pondération équipondérée de référence.
    # Avec 10 ETF, chaque poids initial est égal à 10 %.
    base_weight = 1.0 / NUMBER_OF_ETFS

    # Ajuster les pondérations en fonction des Z-scores
    # et du coefficient de sensibilité lambda.
    raw_weights = base_weight * (
        1 + lambda_value * z_scores
    )

    # --------------------------------------------------------
    # Étape 5 : Application des contraintes de portefeuille
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Étape 5 : Application des contraintes de portefeuille
    # --------------------------------------------------------

    # Remplacer les pondérations négatives par zéro.
    # Cette contrainte correspond à une stratégie long-only.
    raw_weights = raw_weights.clip(lower=0)

    # Normaliser les pondérations pour que leur somme
    # soit égale à 100 % à chaque date de rebalancement.
    weights = raw_weights.div(
        raw_weights.sum(axis=1),
        axis=0
    )

    # --------------------------------------------------------
    # Étape 6 : Format et vérification des pondérations
    # --------------------------------------------------------

    # Retourner les poids cibles selon le format commun
    # aux différentes stratégies du projet.
    return _format_momentum_weights(
        weights,
        calendar_dates
    )
