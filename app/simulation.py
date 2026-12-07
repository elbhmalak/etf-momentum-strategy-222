"""Chargement et simulation partagés par les pages du dashboard."""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data import BACKTEST_TARGET_START_DATE
from src.strategies import (
    equal_weight_strategy, classical_momentum_strategy, dynamic_momentum_strategy,
)
from src.backtest import run_backtest, run_benchmark
from src.benchmark_data import BENCHMARK_FILE, load_benchmark_data

STRATEGIES = ["Equal Weight", "Momentum classique", "Momentum dynamique"]
BENCHMARK = "MSCI Europe"
FREQUENCIES = ["Mensuel", "Trimestriel", "Semestriel"]


@st.cache_data(show_spinner=False)
def _load_etf_data(path, modified_ns):
    return pd.read_csv(path, parse_dates=["Date"])


def load_etf_data():
    path = ROOT_DIR / "data" / "raw" / "etf_prices_daily.csv"
    return _load_etf_data(path, path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False, max_entries=128)
def calculate_allocations(
    data,
    strategy,
    lookback,
    lambda_value,
    top_n,
    frequency,
):

    if strategy == "Equal Weight":

        weights = equal_weight_strategy(data)

    elif strategy == "Momentum classique":

        weights = classical_momentum_strategy(
            data,
            lookback=lookback,
            top_n=top_n,
        )

    elif strategy == "Momentum dynamique":

        weights = dynamic_momentum_strategy(
            data,
            lookback=lookback,
            lambda_value=lambda_value,
        )

    else:
        raise ValueError(f"Stratégie inconnue : {strategy}")

    if frequency not in FREQUENCIES:
        raise ValueError(f"Fréquence inconnue : {frequency}")

    weights = weights.copy()

    weights["Date"] = pd.to_datetime(weights["Date"])

    # Harmoniser la période des stratégies.
    weights = weights.loc[
        weights["Date"] >= (pd.Timestamp(BACKTEST_TARGET_START_DATE).to_period("M") - 1).start_time
    ]

    # Sélectionner les dates de rebalancement.
    if frequency == "Trimestriel":

        weights = weights.loc[
            weights["Date"].dt.month.isin([3, 6, 9, 12])
        ]

    elif frequency == "Semestriel":

        weights = weights.loc[
            weights["Date"].dt.month.isin([6, 12])
        ]

    return weights.sort_values("Date").reset_index(drop=True)


@st.cache_data(show_spinner=False, max_entries=128)
def calculate_simulation(
    data,
    strategy,
    lookback,
    lambda_value,
    top_n,
    frequency,
    start_date,
    end_date,
    initial_capital,
    fees_bps,
):

    weights = calculate_allocations(
        data,
        strategy,
        lookback,
        lambda_value,
        top_n,
        frequency,
    )

    return run_backtest(
        data,
        weights,
        start_date=start_date,
        end_date=end_date,
        initial_capital=initial_capital,
        transaction_cost_bps=fees_bps,
    )


@st.cache_data(show_spinner=False)
def _get_benchmark(path, modified_ns):
    return load_benchmark_data(path)


def get_benchmark():
    return _get_benchmark(BENCHMARK_FILE, BENCHMARK_FILE.stat().st_mtime_ns)


def get_comparison_results(settings):

    data = load_etf_data()

    results = {}

    for strategy in STRATEGIES:

        results[strategy], _ = calculate_simulation(
            data,
            strategy,
            settings["lookback"],
            (
                settings["lambda_value"]
                if strategy == "Momentum dynamique"
                else 0
            ),
            (
                settings["top_n"]
                if strategy == "Momentum classique"
                else 10
            ),
            settings["frequency"],
            settings["start_date"],
            settings["end_date"],
            settings["initial_capital"],
            settings["fees_bps"],
        )

    results[BENCHMARK] = run_benchmark(
        get_benchmark(),
        results["Equal Weight"].index,
        initial_capital=settings["initial_capital"],
    )

    return results
