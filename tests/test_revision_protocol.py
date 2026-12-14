"""Regression tests for the leakage-controlled revision protocol."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.evaluation.config import load_revision_config
from src.evaluation.features import assert_no_future_features, select_revision_features
from src.evaluation.metrics import (
    choose_classification_threshold,
    choose_selection_threshold,
    evaluate_selective_predictions,
    risk_coverage_curve,
    safe_binary_metrics,
)
from src.evaluation.models import MajorityClassClassifier
from src.evaluation.prediction import PlattProbabilityCalibrator
from src.evaluation.splitting import chronological_revision_split
from src.evaluation.uncertainty import ticker_clustered_bootstrap


class RevisionProtocolTests(unittest.TestCase):
    """Test the protocol invariants required by the revision brief."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_revision_config("configs/revision_evaluation.json")
        cls.prices = pd.DataFrame(
            {
                "ticker": "AAA",
                "date": pd.bdate_range("2020-01-01", "2026-05-20"),
                "close": 10.0,
            }
        )

    def test_no_future_feature_leakage(self) -> None:
        frame = pd.DataFrame(
            {
                "event_type": ["cash_dividend"],
                "close_a": [10.0],
                "pre_return_5d": [0.1],
                "close_a_plus_1": [11.0],
                "abnormal_return_3d": [0.2],
                "label_abnormal_3d": [1],
                "event_signal_score": [0.8],
            }
        )
        features = select_revision_features(frame)
        self.assertEqual(features, ["event_type", "close_a", "pre_return_5d"])
        assert_no_future_features(features)

    def test_t7_metadata_is_not_a_feature(self) -> None:
        frame = pd.DataFrame(
            {
                "pre_return_3d": [0.01, -0.02],
                "t7_anchor_definition": ["adjusted_exright", "adjusted_exright"],
                "t7_market_benchmark_source": ["equal_weight", "equal_weight"],
                "t7_label_threshold": [0.01, 0.01],
                "abnormal_return_7d": [0.03, -0.04],
                "close_a_plus_7": [10.3, 9.6],
                "label_abnormal_7d": [1, 0],
            }
        )
        features = select_revision_features(frame)
        self.assertEqual(features, ["pre_return_3d"])
        with self.assertRaises(ValueError):
            assert_no_future_features(["close_a_plus_3"])

    def test_train_calibration_test_ordering(self) -> None:
        split = self._synthetic_split()
        self.assertLess(split.train.event_date_revision.max(), split.calibration_fit.event_date_revision.min())
        self.assertLess(split.calibration_fit.event_date_revision.max(), split.calibration_policy.event_date_revision.min())
        self.assertLess(split.calibration_policy.event_date_revision.max(), split.final_test.event_date_revision.min())

    def test_purge_correctness_and_no_label_overlap(self) -> None:
        split = self._synthetic_split()
        self.assertTrue((split.train.outcome_end_date <= self.config.train_end).all())
        self.assertTrue((split.calibration_fit.outcome_end_date <= self.config.calibration_fit_end).all())
        self.assertTrue((split.calibration_policy.outcome_end_date <= self.config.calibration_end).all())
        self.assertGreater(split.audit["partitions"]["train"]["purged"], 0)

    def test_no_future_label_window_overlap_between_partitions(self) -> None:
        split = self._synthetic_split()
        self.assertLess(split.train.outcome_end_date.max(), split.calibration_fit.event_date_revision.min())
        self.assertLess(split.calibration_policy.outcome_end_date.max(), split.final_test.event_date_revision.min())

    def test_embargo_correctness(self) -> None:
        split = self._synthetic_split()
        calendar = pd.DatetimeIndex(self.prices.date)
        forbidden = set(calendar[calendar >= self.config.final_test_start][: self.config.embargo_window])
        self.assertTrue(forbidden.isdisjoint(set(split.final_test.event_date_revision)))
        self.assertGreater(split.audit["partitions"]["final_test"]["embargoed"], 0)

    def test_calibration_fit_partition_guard(self) -> None:
        calibrator = PlattProbabilityCalibrator()
        with self.assertRaises(ValueError):
            calibrator.fit(np.array([0.2, 0.8]), np.array([0, 1]), partition_name="final_test")
        calibrator.fit(np.array([0.2, 0.8, 0.3, 0.7]), np.array([0, 1, 0, 1]))
        transformed = calibrator.transform(np.array([0.4, 0.6]))
        self.assertEqual(len(transformed), 2)

    def test_threshold_selection_partition_guard(self) -> None:
        y = np.array([0, 1, 0, 1])
        p = np.array([0.2, 0.8, 0.4, 0.6])
        with self.assertRaises(ValueError):
            choose_classification_threshold(y, p, partition_name="final_test")
        threshold, _ = choose_classification_threshold(y, p)
        self.assertTrue(0 <= threshold <= 1)

    def test_selection_threshold_not_optimized_on_final_test(self) -> None:
        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.9, 0.4, 0.6])
        with self.assertRaises(ValueError):
            choose_selection_threshold(y, p, 0.5, 0.2, 1, partition_name="final_test")

    def test_coverage_and_selective_risk(self) -> None:
        result = evaluate_selective_predictions(
            np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.49, 0.51]), 0.5, 0.8
        )
        self.assertEqual(result["selected_n"], 2)
        self.assertAlmostEqual(result["coverage"], 0.5)
        self.assertAlmostEqual(result["risk"], 0.0)

    def test_selective_accuracy_is_one_minus_risk(self) -> None:
        result = evaluate_selective_predictions(
            np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5, 0.5
        )
        self.assertAlmostEqual(result["selective_accuracy"], 1.0 - result["risk"])

    def test_aurc_calculation(self) -> None:
        curve, aurc = risk_coverage_curve(
            np.array([0, 1, 0, 1, 0, 1]),
            np.array([0.1, 0.9, 0.2, 0.8, 0.45, 0.55]),
            0.5,
        )
        self.assertFalse(curve.empty)
        self.assertTrue(0 <= aurc <= 1)

    def test_empty_selected_set_handling(self) -> None:
        result = evaluate_selective_predictions(np.array([0, 1]), np.array([0.4, 0.6]), 0.5, 0.99)
        self.assertEqual(result["selected_n"], 0)
        self.assertTrue(np.isnan(result["risk"]))

    def test_single_class_handling(self) -> None:
        metrics = safe_binary_metrics(np.array([1, 1, 1]), np.array([0.6, 0.7, 0.8]), 0.5)
        self.assertTrue(np.isnan(metrics["roc_auc"]))
        self.assertTrue(np.isnan(metrics["balanced_accuracy"]))

    def test_majority_baseline_uses_training_prevalence(self) -> None:
        model = MajorityClassClassifier().fit(pd.DataFrame({"x": [1, 2, 3, 4]}), np.array([0, 0, 0, 1]))
        probabilities = model.predict_proba(pd.DataFrame({"x": [5, 6]}))[:, 1]
        np.testing.assert_allclose(probabilities, np.array([0.25, 0.25]))
        self.assertTrue(((probabilities >= 0.5).astype(int) == 0).all())

    def test_bootstrap_reproducibility(self) -> None:
        frame = pd.DataFrame(
            {
                "ticker": ["A", "A", "B", "B", "C", "C"],
                "target": [0, 1, 0, 1, 0, 1],
                "probability": [0.2, 0.7, 0.4, 0.8, 0.3, 0.6],
            }
        )
        first = ticker_clustered_bootstrap(frame, "probability", "target", "ticker", 0.5, 20, 42)
        second = ticker_clustered_bootstrap(frame, "probability", "target", "ticker", 0.5, 20, 42)
        pd.testing.assert_frame_equal(first, second)

    def _synthetic_split(self):
        dates = pd.to_datetime(
            [
                "2020-12-01",
                "2021-06-01",
                "2022-06-01",
                "2023-06-01",
                "2023-12-20",
                "2023-12-28",
                "2024-01-01",
                "2024-01-02",
                "2024-02-01",
                "2024-06-15",
                "2024-06-28",
                "2024-07-01",
                "2024-07-02",
                "2024-08-01",
                "2024-12-20",
                "2024-12-27",
                "2025-01-01",
                "2025-01-02",
                "2025-02-01",
                "2026-01-10",
            ]
        )
        frame = pd.DataFrame({"adjusted_event_date": dates, "target": [0, 1] * 10})
        return chronological_revision_split(frame, self.prices, self.config)


if __name__ == "__main__":
    unittest.main()
