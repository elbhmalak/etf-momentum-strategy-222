
"""Validation des calendriers de rebalancement."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "app"),
)

from simulation import calculate_allocations
from src.backtest import run_backtest, run_benchmark
from src.benchmark_data import load_benchmark_data


class RebalancingCalendarTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = pd.read_csv(
            "data/raw/etf_prices_daily.csv",
            parse_dates=["Date"],
        )

    def check_frequency(self, frequency, months):

        weights = calculate_allocations(
            self.data,
            "Momentum dynamique",
            12,
            0.5,
            10,
            frequency,
        )

        self.assertTrue(
            weights["Date"].dt.month.isin(months).all()
        )

        results, allocations = run_backtest(
            self.data,
            weights,
            start_date="2020-01-01",
            end_date="2025-12-31",
            initial_capital=100000,
            transaction_cost_bps=10,
        )

        expected_dates = set()

        for signal_date in weights["Date"]:

            if signal_date < results.index[0]:
                continue

            position = results.index.searchsorted(
                signal_date,
                side="right",
            )

            if position < len(results):
                expected_dates.add(results.index[position])

        actual_dates = set(
            results.index[results["Rebalanced"]][1:]
        )

        self.assertEqual(actual_dates, expected_dates)

        np.testing.assert_allclose(
            allocations.sum(axis=1),
            1.0,
        )

        self.assertTrue(
            (results["Transaction_Cost"] >= -1e-8).all()
        )

        benchmark = run_benchmark(
            load_benchmark_data(),
            results.index,
            initial_capital=100000,
        )

        self.assertTrue(
            benchmark.index.equals(results.index)
        )

        self.assertFalse(
            benchmark["Portfolio_Value"].isna().any()
        )

    def test_monthly(self):

        self.check_frequency(
            "Mensuel",
            list(range(1, 13)),
        )

    def test_quarterly(self):

        self.check_frequency(
            "Trimestriel",
            [3, 6, 9, 12],
        )

    def test_semiannual(self):

        self.check_frequency(
            "Semestriel",
            [6, 12],
        )


if __name__ == "__main__":
    unittest.main()
