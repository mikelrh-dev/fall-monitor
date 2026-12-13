import unittest

from fallmonitor.experimentacion.evaluacion import event_level_metrics


class EventLevelMetricsTest(unittest.TestCase):
    def test_scores_only_binary_event_labels_and_counts_mixed_separately(self):
        metrics = event_level_metrics(
            [
                ("fall", True),
                ("fall", False),
                ("not_fallen", True),
                ("not_fallen", False),
                ("mixed", True),
            ]
        )

        self.assertEqual(
            {key: metrics[key] for key in ("tp", "fn", "fp", "tn", "excluded_mixed")},
            {"tp": 1, "fn": 1, "fp": 1, "tn": 1, "excluded_mixed": 1},
        )
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1"], 0.5)

    def test_undefined_metrics_are_null_when_no_positive_predictions_or_labels(self):
        metrics = event_level_metrics([("not_fallen", False)])

        self.assertIsNone(metrics["precision"])
        self.assertIsNone(metrics["recall"])
        self.assertIsNone(metrics["f1"])


if __name__ == "__main__":
    unittest.main()
