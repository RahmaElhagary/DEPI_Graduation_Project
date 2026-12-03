import unittest

import numpy as np
import pandas as pd

from src.evaluation import calculate_metrics, chronological_splits, rmspe


class EvaluationTests(unittest.TestCase):
    def test_chronological_splits_keep_each_date_in_one_partition(self):
        dates = pd.date_range("2020-01-01", periods=30, freq="D")
        frame = pd.DataFrame({
            "Date": np.repeat(dates, 2),
            "Store": np.tile([1, 2], len(dates)),
        })

        splits = chronological_splits(frame, n_splits=2, test_size_days=5)

        self.assertEqual(len(splits), 2)
        for train_indices, validation_indices in splits:
            train_dates = set(frame.iloc[train_indices]["Date"])
            validation_dates = set(frame.iloc[validation_indices]["Date"])
            self.assertTrue(train_dates.isdisjoint(validation_dates))
            self.assertLess(max(train_dates), min(validation_dates))
            self.assertEqual(len(validation_dates), 5)

    def test_rmspe_excludes_zero_actual_sales(self):
        score = rmspe(
            np.array([0.0, 100.0, 200.0]),
            np.array([500.0, 110.0, 180.0]),
        )

        self.assertAlmostEqual(score, np.sqrt((0.1**2 + 0.1**2) / 2))
        self.assertTrue(np.isnan(rmspe(np.array([0.0]), np.array([50.0]))))

    def test_metrics_clip_negative_predictions(self):
        metrics = calculate_metrics(
            np.array([0.0, 100.0]),
            np.array([-10.0, 90.0]),
        )

        self.assertAlmostEqual(metrics["mae"], 5.0)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(50.0))


if __name__ == "__main__":
    unittest.main()
