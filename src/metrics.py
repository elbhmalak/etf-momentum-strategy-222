
"""
Indicateurs de performance et de risque des portefeuilles.
"""

import numpy as np
import pandas as pd


TRADING_DAYS = 252


# ============================================================
# DRAWDOWN
# ============================================================

def calculate_drawdown(values, initial_capital=None):

    running_max = values.cummax()

    if initial_capital is not None:

        running_max = running_max.clip(
            lower=initial_capital
        )

    return values / running_max - 1


# ============================================================
# INDICATEURS DE PERFORMANCE
# ============================================================

def calculate_metrics(
    results,
    initial_capital,
    risk_free_rate=0.0,
    benchmark_returns=None,
):

    values = results["Portfolio_Value"]

    # La première ligne représente l'investissement initial
    # et non une journée complète d'exposition au marché.
    returns = results["Return"].iloc[1:].dropna()

    if len(returns) < 2:
        raise ValueError("Historique insuffisant.")

    years = (
        (values.index[-1] - values.index[0]).days
        / 365.25
    )

    if years <= 0:
        raise ValueError("Durée de simulation invalide.")

    final_value = values.iloc[-1]

    total_return = (
        final_value / initial_capital - 1
    )

    annual_return = (
        (final_value / initial_capital) ** (1 / years)
        - 1
    )

    volatility = (
        returns.std() * np.sqrt(TRADING_DAYS)
    )

    daily_risk_free = (
        (1 + risk_free_rate) ** (1 / TRADING_DAYS)
        - 1
    )

    excess_returns = returns - daily_risk_free

    sharpe = (
        excess_returns.mean()
        / returns.std()
        * np.sqrt(TRADING_DAYS)
        if returns.std() > 0
        else np.nan
    )

    drawdown = calculate_drawdown(
        values,
        initial_capital,
    )

    max_drawdown = drawdown.min()

    total_cost = results["Transaction_Cost"].sum()

    annual_turnover = (
        results["Turnover"].sum() / years
    )

    metrics = {
        "Final value": final_value,
        "Total return": total_return,
        "Annualized return": annual_return,
        "Annualized volatility": volatility,
        "Sharpe ratio": sharpe,
        "Maximum drawdown": max_drawdown,
        "Annualized turnover": annual_turnover,
        "Total transaction costs": total_cost,
    }

    # ========================================================
    # COMPARAISON AU BENCHMARK
    # ========================================================

    if benchmark_returns is not None:

        aligned = pd.concat(
            [
                returns.rename("Portfolio"),
                benchmark_returns.rename("Benchmark"),
            ],
            axis=1,
            join="inner",
        ).dropna()

        active_returns = (
            aligned["Portfolio"]
            - aligned["Benchmark"]
        )

        tracking_error = (
            active_returns.std()
            * np.sqrt(TRADING_DAYS)
        )

        information_ratio = (
            active_returns.mean()
            / active_returns.std()
            * np.sqrt(TRADING_DAYS)
            if active_returns.std() > 0
            else np.nan
        )

        metrics["Tracking error"] = tracking_error

        metrics["Information ratio"] = information_ratio

    return metrics
