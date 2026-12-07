"""Boundary and deterministic-selection tests for nested temporal validation."""
import unittest
from pathlib import Path
import pandas as pd
from src.prediction import build_prediction_panel, expanding_splits, XGB_PARAMETERS
from src.model_selection import regularized_xgb_candidates, nested_inner_splits, choose_candidate


class NestedSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel, _ = build_prediction_panel(Path(__file__).resolve().parents[1] / 'data' / 'raw')

    def test_inner_labels_never_cross_outer_fit(self):
        for outer_year, outer_fit, outer_train, outer_val in expanding_splits(self.panel):
            folds = list(nested_inner_splits(outer_train, outer_fit))
            self.assertEqual(len(folds), outer_year - 2004)
            seen = set()
            for year, fit, train, val in folds:
                self.assertLess(train.Target_End_Date.max(), fit)
                self.assertLess(val.Target_End_Date.max(), outer_fit)
                self.assertTrue(set(val.index).issubset(set(outer_train.index)))
                self.assertFalse(set(val.index).intersection(outer_val.index))
                self.assertFalse(seen.intersection(val.Decision_Date))
                seen.update(val.Decision_Date)
            self.assertEqual(folds[0][2].Decision_Date.nunique(), 44)
            self.assertEqual(folds[-1][3].Decision_Date.nunique(), 11)

    def test_reject_unrealized_outer_labels(self):
        with self.assertRaises(ValueError):
            list(nested_inner_splits(self.panel, pd.Timestamp('2006-01-01')))

    def test_fixed_candidate_matches_reference(self):
        candidates = regularized_xgb_candidates()
        self.assertEqual(candidates['C0_reference'], XGB_PARAMETERS)
        self.assertEqual(len(candidates), 7)
        self.assertTrue(all(p['max_depth'] <= 2 for p in candidates.values()))

    def test_selection_primary_metric_and_tie_break(self):
        candidates = regularized_xgb_candidates()
        scores = pd.DataFrame({'Candidate': list(candidates), 'Selection_Rank_IC': [0.1] * 7})
        self.assertEqual(choose_candidate(scores, candidates), 'C1_stump_50')
        scores.loc[scores.Candidate.eq('C5_depth2_100_strong'), 'Selection_Rank_IC'] = 0.11
        self.assertEqual(choose_candidate(scores, candidates), 'C5_depth2_100_strong')


if __name__ == '__main__':
    unittest.main()
