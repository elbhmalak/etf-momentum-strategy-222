
"""
Moteur commun de backtesting des stratégies ETF.

Simulation historique des portefeuilles avec rebalancement,
évolution naturelle des pondérations et coûts de transaction.
"""

import numpy as np
import pandas as pd

from .data import INVESTMENT_UNIVERSE


TICKERS = sorted(INVESTMENT_UNIVERSE)


# ============================================================
# PRÉPARATION DES PRIX
# ============================================================

def prepare_prices(etf_data):

    data = etf_data.copy()

    data["Date"] = pd.to_datetime(data["Date"])

    prices = (
        data.pivot(
            index="Date",
            columns="Ticker",
            values="Adj_Close",
        )
        .sort_index()
        .reindex(columns=TICKERS)
    )

    prices = prices.where(
        np.isfinite(prices) & prices.gt(0)
    )

    # Conserver les séances disposant de prix valides
    # pour l'ensemble des ETF.
    prices = prices.dropna()

    if prices.empty:
        raise ValueError("Aucun prix commun disponible.")

    return prices


# ============================================================
# CALCUL DU REBALANCEMENT ET DES FRAIS
# ============================================================

def rebalance_portfolio(holdings, target_weights, fee_rate):

    portfolio_value = holdings.sum()

    # Recherche de la valeur investissable après paiement
    # des frais, afin de respecter la contrainte de budget.
    low = 0.0
    high = portfolio_value

    for _ in range(60):

        invested_value = (low + high) / 2

        target_holdings = (
            target_weights * invested_value
        )

        traded_amount = np.abs(
            target_holdings - holdings
        ).sum()

        fees = fee_rate * traded_amount

        if invested_value + fees > portfolio_value:
            high = invested_value
        else:
            low = invested_value

    new_holdings = target_weights * low

    traded_amount = np.abs(
        new_holdings - holdings
    ).sum()

    fees = portfolio_value - new_holdings.sum()

    turnover = (
        traded_amount / (2 * portfolio_value)
        if portfolio_value > 0 else 0.0
    )

    return new_holdings, fees, turnover, traded_amount


# ============================================================
# MOTEUR DE BACKTESTING
# ============================================================

def run_backtest(
    etf_data,
    weights,
    start_date,
    end_date,
    initial_capital=100000,
    transaction_cost_bps=10,
):

    if (
        not np.isfinite(initial_capital)
        or initial_capital <= 0
    ):
        raise ValueError("Capital initial invalide.")

    if (
        not np.isfinite(transaction_cost_bps)
        or not 0 <= transaction_cost_bps < 10000
    ):
        raise ValueError("Frais de transaction invalides.")

    start_date = pd.Timestamp(start_date)
    end_date = pd.Timestamp(end_date)

    if start_date >= end_date:
        raise ValueError("Période de backtesting invalide.")

    fee_rate = transaction_cost_bps / 10000

    prices = prepare_prices(etf_data)

    prices = prices.loc[start_date:end_date]

    if len(prices) < 2:
        raise ValueError("Période de simulation insuffisante.")

    targets = weights.copy()

    targets["Date"] = pd.to_datetime(targets["Date"])

    targets = (
        targets.set_index("Date")[TICKERS]
        .sort_index()
        .astype(float)
    )

    if targets.index.has_duplicates:
        raise ValueError("Dates d'allocation dupliquées.")

    if not np.isfinite(targets.to_numpy()).all():
        raise ValueError("Pondérations invalides.")

    if (targets < 0).any().any():
        raise ValueError("Pondérations négatives.")

    if not np.allclose(targets.sum(axis=1), 1.0):
        raise ValueError("Les poids doivent totaliser 100 %.")

    # Utiliser uniquement des signaux strictement antérieurs
    # à la première séance d'investissement.
    initial_signals = targets.loc[
        targets.index < prices.index[0]
    ]

    if initial_signals.empty:
        raise ValueError(
            "Aucune allocation disponible avant le début."
        )

    initial_weights = initial_signals.iloc[-1].to_numpy()

    # ========================================================
    # CALENDRIER D'EXÉCUTION
    # ========================================================

    execution_schedule = {}

    for signal_date, target in targets.iterrows():

        if signal_date < prices.index[0]:
            continue

        # Exécution à la clôture de la première séance
        # disponible strictement après la date du signal.
        position = prices.index.searchsorted(
            signal_date,
            side="right",
        )

        if position < len(prices):

            execution_date = prices.index[position]

            execution_schedule[execution_date] = (
                target.to_numpy()
            )

    # ========================================================
    # INVESTISSEMENT INITIAL
    # ========================================================

    # Les frais du premier achat sont également comptabilisés.
    initial_value = initial_capital / (1 + fee_rate)

    holdings = initial_weights * initial_value

    initial_fees = initial_capital - initial_value

    records = [{
        "Date": prices.index[0],
        "Portfolio_Value": initial_value,
        "Return": initial_value / initial_capital - 1,
        "Turnover": 0.0,
        "Transaction_Cost": initial_fees,
        "Traded_Amount": initial_value,
        "Rebalanced": True,
    }]

    allocation_records = [{
        "Date": prices.index[0],
        **dict(zip(TICKERS, initial_weights)),
    }]

    daily_returns = prices.pct_change(fill_method=None)

    # ========================================================
    # SIMULATION JOUR APRÈS JOUR
    # ========================================================

    for current_date in prices.index[1:]:

        previous_value = holdings.sum()

        # Laisser évoluer les positions selon les prix.
        asset_returns = daily_returns.loc[
            current_date, TICKERS
        ].to_numpy()

        holdings = holdings * (1 + asset_returns)

        fees = 0.0
        turnover = 0.0
        traded_amount = 0.0

        rebalanced = current_date in execution_schedule

        # Appliquer les nouvelles allocations uniquement
        # aux dates d'exécution prévues.
        if rebalanced:

            target_weights = execution_schedule[current_date]

            (
                holdings,
                fees,
                turnover,
                traded_amount,
            ) = rebalance_portfolio(
                holdings,
                target_weights,
                fee_rate,
            )

        portfolio_value = holdings.sum()

        portfolio_return = (
            portfolio_value / previous_value - 1
        )

        records.append({
            "Date": current_date,
            "Portfolio_Value": portfolio_value,
            "Return": portfolio_return,
            "Turnover": turnover,
            "Transaction_Cost": fees,
            "Traded_Amount": traded_amount,
            "Rebalanced": rebalanced,
        })

        # Enregistrer les pondérations réelles,
        # y compris entre deux rebalancements.
        current_weights = holdings / portfolio_value

        allocation_records.append({
            "Date": current_date,
            **dict(zip(TICKERS, current_weights)),
        })

    results = pd.DataFrame(records).set_index("Date")

    allocations = (
        pd.DataFrame(allocation_records)
        .set_index("Date")
    )

    results["Cumulative_Cost"] = (
        results["Transaction_Cost"].cumsum()
    )

    results["Cumulative_Return"] = (
        results["Portfolio_Value"] / initial_capital - 1
    )

    results["Base_100"] = (
        results["Portfolio_Value"] / initial_capital * 100
    )

    return results, allocations


# ============================================================
# BENCHMARK MSCI EUROPE
# ============================================================

def run_benchmark(
    benchmark_data,
    dates,
    initial_capital=100000,
):

    benchmark = benchmark_data.copy()

    benchmark["Date"] = pd.to_datetime(benchmark["Date"])

    levels = (
        benchmark.set_index("Date")["Benchmark_Level"]
        .sort_index()
    )

    dates = pd.DatetimeIndex(dates)

    if dates.min() < levels.index.min():
        raise ValueError("Historique du benchmark insuffisant.")

    if dates.max() > levels.index.max():
        raise ValueError("Fin de période du benchmark indisponible.")

    # Utiliser le dernier niveau connu sur les jours
    # où le calendrier du benchmark diffère de celui des ETF.
    aligned_levels = (
        levels.reindex(levels.index.union(dates))
        .sort_index()
        .ffill()
        .reindex(dates)
    )

    if aligned_levels.isna().any():
        raise ValueError("Niveaux du benchmark indisponibles.")

    values = (
        aligned_levels / aligned_levels.iloc[0]
        * initial_capital
    )

    results = pd.DataFrame(index=dates)

    results.index.name = "Date"

    results["Portfolio_Value"] = values

    results["Return"] = values.pct_change().fillna(0)

    results["Turnover"] = 0.0

    results["Transaction_Cost"] = 0.0

    results["Cumulative_Cost"] = 0.0

    results["Cumulative_Return"] = (
        values / initial_capital - 1
    )

    results["Base_100"] = (
        values / initial_capital * 100
    )

    return results
