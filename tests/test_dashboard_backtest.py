
import unittest

import numpy as np
import pandas as pd

from src.strategies import dynamic_momentum_strategy
from src.backtest import run_backtest, run_benchmark
from src.benchmark_data import load_benchmark_data
from src.metrics import calculate_metrics


class TestDashboardBacktest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = pd.read_csv(
            "data/raw/etf_prices_daily.csv",
            parse_dates=["Date"],
        )

        cls.weights = dynamic_momentum_strategy(
            cls.data,
            lookback=12,
            lambda_value=0.5,
        )

        cls.gross, cls.gross_allocations = run_backtest(
            cls.data,
            cls.weights,
            start_date="2004-01-01",
            end_date="2025-12-31",
            initial_capital=100000,
            transaction_cost_bps=0,
        )

        cls.net, cls.net_allocations = run_backtest(
            cls.data,
            cls.weights,
            start_date="2004-01-01",
            end_date="2025-12-31",
            initial_capital=100000,
            transaction_cost_bps=10,
        )

    def test_weights(self):

        self.assertTrue(
            np.allclose(
                self.net_allocations.sum(axis=1),
                1.0,
            )
        )

        self.assertTrue(
            (self.net_allocations >= 0).all().all()
        )

    def test_transaction_costs(self):

        self.assertAlmostEqual(
            self.gross["Transaction_Cost"].sum(),
            0.0,
            places=6,
        )

        self.assertGreater(
            self.net["Transaction_Cost"].sum(),
            0,
        )

        self.assertLess(
            self.net["Portfolio_Value"].iloc[-1],
            self.gross["Portfolio_Value"].iloc[-1],
        )

    def test_portfolio_value(self):

        self.assertTrue(
            (self.net["Portfolio_Value"] > 0).all()
        )

        expected_value = (
            100000 * (1 + self.net["Return"]).cumprod()
        )

        np.testing.assert_allclose(
            self.net["Portfolio_Value"],
            expected_value,
        )

    def test_benchmark_and_metrics(self):

        benchmark_data = load_benchmark_data()

        benchmark = run_benchmark(
            benchmark_data,
            self.net.index,
            initial_capital=100000,
        )

        self.assertTrue(
            benchmark.index.equals(self.net.index)
        )

        metrics = calculate_metrics(
            self.net,
            initial_capital=100000,
            benchmark_returns=benchmark["Return"],
        )

        print("\n--- Momentum dynamique ---")

        for name, value in metrics.items():

            print(f"{name}: {value:.4f}")

        self.assertTrue(
            np.isfinite(metrics["Annualized return"])
        )

        self.assertGreaterEqual(
            metrics["Annualized volatility"],
            0,
        )

        self.assertLessEqual(
            metrics["Maximum drawdown"],
            0,
        )


if __name__ == "__main__":

    unittest.main()
