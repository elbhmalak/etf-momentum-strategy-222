"""Checks for query isolation, relevance direction, ties and ranking diagnostics."""
import unittest
import numpy as np
import pandas as pd
from src.ranking import ranking_training_data, tail_weights, ranking_monthly_diagnostics, circular_block_intervals


class RankingTests(unittest.TestCase):
    def make_frame(self):
        return pd.DataFrame({"Decision_Date": np.repeat(pd.to_datetime(['2005-01-31', '2005-02-28']), 10),
            "Ticker": list('ABCDEFGHIJ') * 2, "Relative_Return_1M": np.tile(np.arange(10) / 100 - .045, 2),
            "Feature": np.tile(np.arange(10), 2)})

    def test_queries_and_label_direction_after_sort(self):
        frame = self.make_frame().iloc[::-1]
        ordered, labels, qid = ranking_training_data(frame, ['Feature'])
        np.testing.assert_array_equal(qid, np.repeat([0, 1], 10))
        np.testing.assert_array_equal(labels, np.tile(np.arange(10), 2))
        self.assertTrue(ordered.Decision_Date.is_monotonic_increasing)

    def test_equal_returns_share_relevance(self):
        frame = self.make_frame()
        frame.loc[1, 'Relative_Return_1M'] = frame.loc[0, 'Relative_Return_1M']
        ordered, labels, qid = ranking_training_data(frame, ['Feature'])
        self.assertEqual(labels.iloc[0], labels.iloc[1])

    def test_tail_ties_are_neutral_and_permutation_invariant(self):
        scores = pd.Series([5, 5, 5, 5, 4, 3, 2, 1, 0, -1], index=list('ABCDEFGHIJ'))
        weights = tail_weights(scores, 3)
        np.testing.assert_allclose(weights.iloc[:4], .25)
        np.testing.assert_allclose(weights.iloc[4:], 0)
        pd.testing.assert_series_equal(weights, tail_weights(scores.iloc[::-1], 3).reindex(scores.index))
        np.testing.assert_allclose(tail_weights(np.ones(10), 3), .1)
        np.testing.assert_allclose(tail_weights(np.ones(10), 3, False), .1)

    def test_spread_uses_score_direction_and_constant_score_is_undefined_ic(self):
        frame = self.make_frame().iloc[:10].copy()
        frame['Constant'] = 1.0
        detail = ranking_monthly_diagnostics(frame, {'Perfect': 'Feature', 'Neutral': 'Constant'}).set_index('Signal')
        self.assertAlmostEqual(detail.loc['Perfect', 'Rank_IC'], 1.0)
        self.assertAlmostEqual(detail.loc['Perfect', 'Spread_pp'], 7.0)
        self.assertTrue(np.isnan(detail.loc['Neutral', 'Rank_IC']))
        self.assertAlmostEqual(detail.loc['Neutral', 'Spread_pp'], 0.0)
        shifted = frame.assign(Relative_Return_1M=frame.Relative_Return_1M + .5)
        second = ranking_monthly_diagnostics(shifted, {'Perfect': 'Feature', 'Neutral': 'Constant'}).set_index('Signal')
        np.testing.assert_allclose(detail.Spread_pp, second.Spread_pp)

    def test_block_intervals_keep_missing_calendar_rows_and_shared_draws(self):
        values = pd.DataFrame({'a': [1., np.nan, 2., 3., 4., 5.], 'b': [2., np.nan, 4., 6., 8., 10.], 'empty': [np.nan]*6})
        result = circular_block_intervals(values, 2, 100, 42).set_index('Key')
        self.assertEqual(result.loc['a', 'Defined_Months'], 5)
        np.testing.assert_allclose(result.loc['b', ['Mean','Lower_95','Upper_95']].astype(float),
                                   2 * result.loc['a', ['Mean','Lower_95','Upper_95']].astype(float))
        self.assertTrue(np.isnan(result.loc['empty', 'Mean']))


if __name__ == '__main__':
    unittest.main()
