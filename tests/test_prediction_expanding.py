"""Temporal boundary and data-prefix regression checks for prediction research."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.prediction import build_prediction_panel, expanding_splits, MACRO_FEATURES, FINANCE_FEATURES, hac_mean_interval, learning_curve_splits


class ExpandingWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = Path(__file__).resolve().parents[1] / "data" / "raw"
        cls.panel, cls.audits = build_prediction_panel(cls.raw)

    def test_purge_and_unique_oof_dates(self):
        folds = list(expanding_splits(self.panel))
        self.assertEqual(len(folds), 7)
        validation = []
        for year, fit, train, test in folds:
            self.assertLess(train.Target_End_Date.max(), fit)
            self.assertFalse(train.Decision_Date.eq(pd.Timestamp(year - 1, 12, 31)).any())
            self.assertLess(test.Target_End_Date.max(), pd.Timestamp("2013-01-01"))
            self.assertEqual(test.Decision_Date.nunique(), 11 if year == 2012 else 12)
            validation.append(test)
        oof = pd.concat(validation)
        self.assertEqual(len(oof), 830)
        self.assertFalse(oof.duplicated(["Decision_Date", "Ticker"]).any())

    def test_removing_future_data_preserves_features_and_labels(self):
        early, _ = build_prediction_panel(self.raw, "2007-01-01")
        reference = self.panel.loc[self.panel.Decision_Date.isin(early.Decision_Date)].reset_index(drop=True)
        columns = ["Decision_Date", "Ticker", "Relative_Return_1M", "Momentum_Z"] + MACRO_FEATURES + FINANCE_FEATURES
        pd.testing.assert_frame_equal(early[columns], reference[columns], check_dtype=False, atol=1e-12, rtol=1e-12)

    def test_learning_windows_share_endpoints_and_validation(self):
        splits = list(learning_curve_splits(self.panel))
        self.assertEqual(len(splits), 8)
        self.assertEqual({fold for fold, *_ in splits}, {2011, 2012})
        for fold in (2011, 2012):
            windows = [(size, train, val) for year, _, size, train, val in splits if year == fold]
            self.assertEqual([size for size, _, _ in windows], [36, 60, 84, 120])
            reference_val = windows[0][2]
            for size, train, val in windows:
                self.assertEqual(len(train), size * 10)
                self.assertEqual(train.Decision_Date.max(), pd.Timestamp(fold - 1, 11, 30))
                self.assertLess(train.Target_End_Date.max(), pd.Timestamp(fold, 1, 1))
                pd.testing.assert_frame_equal(val, reference_val)
            for (_, smaller, _), (_, larger, _) in zip(windows, windows[1:]):
                self.assertTrue(set(smaller.Decision_Date).issubset(set(larger.Decision_Date)))

    def test_reserved_test_boundary(self):
        with self.assertRaises(ValueError):
            build_prediction_panel(self.raw, "2018-01-01")

    def test_hac_independent_case(self):
        values = np.array([1., 2., 4., 3.])
        self.assertAlmostEqual(hac_mean_interval(values, 0)["HAC_SE"], values.std(ddof=0) / np.sqrt(len(values)))


if __name__ == "__main__":
    unittest.main()
