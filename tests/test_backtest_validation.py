
"""
Validation quantitative du moteur de backtesting.

Tests sur des données synthétiques dont les résultats
financiers sont connus à l'avance.
"""

import unittest

import numpy as np
import pandas as pd

from src.data import INVESTMENT_UNIVERSE

from src.backtest import (
    run_backtest,
    rebalance_portfolio,
)

from src.strategies import (
    equal_weight_strategy,
    classical_momentum_strategy,
    dynamic_momentum_strategy,
)


TICKERS = sorted(INVESTMENT_UNIVERSE)
N = len(TICKERS)

CAPITAL = 100000

DATES = pd.bdate_range(
    "2024-01-02",
    periods=6,
)


# ============================================================
# DONNÉES SYNTHÉTIQUES
# ============================================================

def make_data(price_matrix):

    prices = pd.DataFrame(
        price_matrix,
        index=DATES,
        columns=TICKERS,
    )

    prices.index.name = "Date"
    prices.columns.name = "Ticker"

    return (
        prices.stack()
        .rename("Adj_Close")
        .reset_index()
    )


def make_weights():

    return pd.DataFrame({
        "Date": [pd.Timestamp("2023-12-29")],
        **{
            ticker: [1 / N]
            for ticker in TICKERS
        },
    })


def simulate(data, weights, capital=CAPITAL, fees=0):

    return run_backtest(
        data,
        weights,
        start_date=DATES[0],
        end_date=DATES[-1],
        initial_capital=capital,
        transaction_cost_bps=fees,
    )


# ============================================================
# TESTS DU MOTEUR FINANCIER
# ============================================================

class BacktestValidationTests(unittest.TestCase):

    def test_constant_prices(self):

        data = make_data(
            np.full((len(DATES), N), 100.0)
        )

        results, _ = simulate(
            data,
            make_weights(),
        )

        np.testing.assert_allclose(
            results["Portfolio_Value"],
            CAPITAL,
        )

        np.testing.assert_allclose(
            results["Return"],
            0,
            atol=1e-12,
        )

    def test_known_market_return(self):

        prices = np.full(
            (len(DATES), N),
            100.0,
        )

        prices[1:] = 110.0

        results, _ = simulate(
            make_data(prices),
            make_weights(),
        )

        self.assertAlmostEqual(
            results["Portfolio_Value"].iloc[-1],
            110000,
            places=6,
        )

    def test_initial_transaction_cost(self):

        data = make_data(
            np.full((len(DATES), N), 100.0)
        )

        results, _ = simulate(
            data,
            make_weights(),
            fees=10,
        )

        expected_value = CAPITAL / 1.001

        expected_cost = CAPITAL - expected_value

        self.assertAlmostEqual(
            results["Portfolio_Value"].iloc[0],
            expected_value,
            places=6,
        )

        self.assertAlmostEqual(
            results["Transaction_Cost"].sum(),
            expected_cost,
            places=6,
        )

    def test_capital_proportionality(self):

        prices = np.full(
            (len(DATES), N),
            100.0,
        )

        prices[1:] = 110.0

        data = make_data(prices)

        first, _ = simulate(
            data,
            make_weights(),
            capital=100000,
            fees=10,
        )

        second, _ = simulate(
            data,
            make_weights(),
            capital=200000,
            fees=10,
        )

        np.testing.assert_allclose(
            second["Portfolio_Value"],
            first["Portfolio_Value"] * 2,
        )

        np.testing.assert_allclose(
            second["Transaction_Cost"],
            first["Transaction_Cost"] * 2,
            atol=1e-8,
        )

        np.testing.assert_allclose(
            second["Return"],
            first["Return"],
            atol=1e-12,
        )

    def test_weight_drift(self):

        prices = np.full(
            (len(DATES), N),
            100.0,
        )

        # Le premier ETF double de valeur.
        prices[1:, 0] = 200.0

        results, allocations = simulate(
            make_data(prices),
            make_weights(),
        )

        expected_value = CAPITAL * (N + 1) / N

        expected_weight = 2 / (N + 1)

        self.assertAlmostEqual(
            results["Portfolio_Value"].iloc[-1],
            expected_value,
            places=6,
        )

        self.assertAlmostEqual(
            allocations[TICKERS[0]].iloc[-1],
            expected_weight,
            places=8,
        )

        np.testing.assert_allclose(
            allocations.sum(axis=1),
            1.0,
        )

    def test_rebalance_after_signal(self):

        prices = np.full(
            (len(DATES), N),
            100.0,
        )

        weights = make_weights()

        # Nouveau signal : investir entièrement
        # dans le premier ETF.
        new_signal = {
            "Date": DATES[2],
            **{
                ticker: float(i == 0)
                for i, ticker in enumerate(TICKERS)
            },
        }

        weights = pd.concat(
            [
                weights,
                pd.DataFrame([new_signal]),
            ],
            ignore_index=True,
        )

        results, allocations = simulate(
            make_data(prices),
            weights,
        )

        # Le jour du signal, les anciens poids
        # doivent toujours être appliqués.
        self.assertAlmostEqual(
            allocations.loc[DATES[2], TICKERS[0]],
            1 / N,
        )

        self.assertFalse(
            results.loc[DATES[2], "Rebalanced"]
        )

        # Exécution à la séance suivante.
        self.assertTrue(
            results.loc[DATES[3], "Rebalanced"]
        )

        self.assertAlmostEqual(
            allocations.loc[DATES[3], TICKERS[0]],
            1.0,
        )

    def test_no_anticipation(self):

        prices = np.full(
            (len(DATES), N),
            100.0,
        )

        # Hausse avant l'exécution du nouveau signal.
        prices[2:, 0] = 200.0

        weights = make_weights()

        new_signal = {
            "Date": DATES[2],
            **{
                ticker: float(i == 0)
                for i, ticker in enumerate(TICKERS)
            },
        }

        weights = pd.concat(
            [
                weights,
                pd.DataFrame([new_signal]),
            ],
            ignore_index=True,
        )

        results, _ = simulate(
            make_data(prices),
            weights,
        )

        # Seule la position initiale bénéficie
        # de la hausse, pas la future allocation.
        expected = CAPITAL * (N + 1) / N

        self.assertAlmostEqual(
            results["Portfolio_Value"].iloc[-1],
            expected,
            places=6,
        )

    def test_rebalancing_budget(self):

        holdings = np.full(
            N,
            CAPITAL / N,
        )

        target = np.zeros(N)
        target[0] = 1.0

        fee_rate = 0.001

        new_holdings, fees, turnover, traded = (
            rebalance_portfolio(
                holdings,
                target,
                fee_rate,
            )
        )

        expected_traded = np.abs(
            new_holdings - holdings
        ).sum()

        self.assertAlmostEqual(
            traded,
            expected_traded,
            places=6,
        )

        self.assertAlmostEqual(
            fees,
            fee_rate * expected_traded,
            places=6,
        )

        self.assertAlmostEqual(
            new_holdings.sum() + fees,
            CAPITAL,
            places=6,
        )

        self.assertAlmostEqual(
            turnover,
            expected_traded / (2 * CAPITAL),
            places=8,
        )


# ============================================================
# TESTS SUR LES DONNÉES HISTORIQUES
# ============================================================

class HistoricalEquivalenceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.data = pd.read_csv(
            "data/raw/etf_prices_daily.csv",
            parse_dates=["Date"],
        )

    def test_lambda_zero_equals_equal_weight(self):

        equal = equal_weight_strategy(
            self.data
        ).set_index("Date")

        dynamic = dynamic_momentum_strategy(
            self.data,
            lookback=12,
            lambda_value=0,
        ).set_index("Date")

        common_dates = equal.index.intersection(
            dynamic.index
        )

        self.assertGreater(
            len(common_dates),
            0,
        )

        np.testing.assert_allclose(
            equal.loc[common_dates, TICKERS],
            dynamic.loc[common_dates, TICKERS],
        )

    def test_top_ten_equals_equal_weight(self):

        equal = equal_weight_strategy(
            self.data
        ).set_index("Date")

        classical = classical_momentum_strategy(
            self.data,
            lookback=12,
            top_n=N,
        ).set_index("Date")

        common_dates = equal.index.intersection(
            classical.index
        )

        self.assertGreater(
            len(common_dates),
            0,
        )

        np.testing.assert_allclose(
            equal.loc[common_dates, TICKERS],
            classical.loc[common_dates, TICKERS],
        )


if __name__ == "__main__":

    unittest.main()
