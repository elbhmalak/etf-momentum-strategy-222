
# ETF Momentum Strategy — Interactive Dashboard

## Présentation

Le dashboard constitue une plateforme interactive d'analyse
quantitative de stratégies d'investissement appliquées à
dix ETF européens.

Il permet de simuler, comparer et analyser les performances
historiques de plusieurs stratégies d'allocation.

## Installation

Activer l'environnement virtuel Python du projet, puis installer
les dépendances :

    python -m pip install -r requirements.txt

Depuis la racine du projet, lancer :

    python -m streamlit run app/streamlit_app.py

## Fonctionnalités

### Overview

- Performances historiques des stratégies.
- Comparaison au MSCI Europe.
- Indicateurs de performance et de risque.

### Portfolio Allocation

- Répartition géographique du portefeuille.
- Pondérations cibles et réelles simulées.
- Évolution historique des allocations.
- Montants investis par ETF.
- Indicateurs de diversification.

### Strategy Comparison

- Comparaison des rendements annualisés.
- Rendements par année civile.
- Heatmap des performances.
- Performance relative au benchmark.

### Momentum & Parameters

- Analyse de sensibilité au coefficient lambda.
- Comparaison des horizons Momentum.
- Comparaison des fréquences de rebalancement.
- Analyse de la concentration du portefeuille.

### Risk & Transaction Costs

- Drawdown historique.
- Volatilité glissante.
- Comparaison rendement-risque.
- Performances avec et sans frais de transaction.
- Turnover et coûts cumulés.
- Analyse des périodes de crise.
- Durées de récupération.

### Machine Learning Research

- Présentation des variables macroéconomiques et financières.
- Feature engineering.
- Comparaison des modèles prédictifs.
- Optimisation et régularisation.
- Validation temporelle.
- Learning to Rank.
- Résultats et limites des expérimentations.

Cet onglet présente les résultats de recherche enregistrés
dans les notebooks. Il ne constitue pas une stratégie
d'investissement Machine Learning validée.

## Paramètres interactifs

| Paramètre | Valeur initiale |
|---|---|
| Capital initial | 100 000 USD |
| Date de début | 01/01/2004 |
| Date de fin | 31/12/2025 |
| Horizon Momentum | 12 mois |
| Lambda | 0,5 |
| Nombre d'ETF du Momentum classique | 5 |
| Rebalancement | Mensuel |
| Frais de transaction | 10 bps |

Les valeurs initiales sont des hypothèses de simulation
et non des paramètres optimaux.

Les résultats financiers sont recalculés selon les paramètres
sélectionnés par l'utilisateur.

L'analyse de sensibilité est déclenchée manuellement.
Les résultats de recherche Machine Learning sont indépendants
des paramètres financiers du menu latéral.

## Conventions financières

- Devise de référence : USD.
- Portefeuille long-only.
- Valorisation quotidienne.
- Rebalancement mensuel, trimestriel ou semestriel.
- Exécution après la date de calcul du signal.
- Évolution naturelle des poids entre deux rebalancements.
- Frais proportionnels aux montants achetés et vendus.
- Frais initiaux inclus.
- Absence de liquidation finale.
- Taux sans risque fixé à 0 % pour le ratio de Sharpe.
- Annualisation de la volatilité sur 252 séances.
- Turnover initial exclu du turnover annualisé.
- Benchmark : MSCI Europe Net Total Return USD.

## Sources des données

- Prix historiques ajustés des ETF : Yahoo Finance.
- MSCI Europe Net Total Return USD : Bloomberg.
- Données macroéconomiques : sources documentées
  dans les notebooks et modules de collecte.

## Architecture

- app/ : interface Streamlit et visualisations.
- app/simulation.py : fonctions communes de simulation.
- app/dashboard_utils.py : fonctions graphiques communes.
- src/ : données, stratégies et calculs financiers.
- notebooks/ : analyses et expérimentations.
- tests/ : validation des fonctions du projet.
- .streamlit/ : configuration graphique.

## Validation

Exécuter les tests depuis la racine du projet :

    python -m unittest discover -s tests -v

Les tests couvrent notamment les pondérations, les frais,
les rendements, la dérive des allocations, les calendriers
de rebalancement et la validation temporelle des modèles.

## Limites

Les performances historiques ne garantissent pas les
performances futures.

Les coûts de transaction sont des hypothèses simplifiées.
Le slippage et l'impact de marché ne sont pas explicitement
modélisés.

La sélection interactive des paramètres constitue une
analyse historique exploratoire et non une optimisation
validée hors échantillon.

Les résultats Machine Learning doivent être interprétés
comme des résultats de recherche prédictive.

La validation finale des conventions méthodologiques
est réalisée collectivement par l'équipe.
