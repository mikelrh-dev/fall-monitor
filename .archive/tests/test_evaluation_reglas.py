import unittest

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.clasificador_postura import classify_posture
from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.evento_caida import FallEvent
from fallmonitor.reglas.evaluation_rules import (
    FallReference,
    evaluate_fall_events,
    evaluate_postures,
)


class PostureEvaluationTest(unittest.TestCase):
    def test_reports_confusion_per_class_macro_f1_and_abstention_coverage(self):
        report = evaluate_postures(
            [
                Posture.STANDING,
                Posture.SITTING,
                Posture.LYING,
                Posture.STANDING,
            ],
            [
                Posture.STANDING,
                Posture.UNKNOWN,
                Posture.LYING,
                Posture.SITTING,
            ],
        )

        self.assertEqual(report.confusion["STANDING"]["STANDING"], 1)
        self.assertEqual(report.confusion["STANDING"]["SITTING"], 1)
        self.assertEqual(report.confusion["SITTING"]["UNKNOWN"], 1)
        self.assertEqual(report.coverage, 0.75)
        self.assertAlmostEqual(report.macro_f1, 5 / 9)

    def test_rejects_unlabelled_references_and_length_mismatch(self):
        with self.assertRaises(ValueError):
            evaluate_postures([Posture.UNKNOWN], [Posture.UNKNOWN])
        with self.assertRaises(ValueError):
            evaluate_postures([Posture.STANDING], [])

    def test_synthetic_pose_scenarios_report_abstention_separately(self):
        scenarios = [
            (
                Posture.STANDING,
                ((50, 20), (50, 70), (50, 120), (50, 170)),
                (0, 0, 100, 180),
            ),
            (
                Posture.SITTING,
                ((50, 20), (50, 80), (90, 85), (90, 140)),
                (0, 0, 100, 180),
            ),
            (
                Posture.LYING,
                ((20, 50), (70, 50), (110, 50), (150, 50)),
                (0, 0, 180, 80),
            ),
            (
                Posture.STANDING,
                ((20, 30), (20, 30), (20, 30), (20, 30)),
                (0, 0, 100, 180),
            ),
        ]
        predictions = [
            classify_posture(synthetic_detection(points, box)).posture
            for _, points, box in scenarios
        ]

        report = evaluate_postures(
            [expected for expected, _, _ in scenarios],
            predictions,
        )

        self.assertAlmostEqual(report.macro_f1, 8 / 9)
        self.assertEqual(report.coverage, 0.75)
        self.assertEqual(predictions[-1], Posture.UNKNOWN)


class FallEventEvaluationTest(unittest.TestCase):
    def test_matches_events_once_per_session_and_reports_delay_and_exposure(self):
        expected = [
            FallReference("a", 1_000_000_000),
            FallReference("a", 5_000_000_000),
            FallReference("b", 1_000_000_000),
        ]
        events = [
            FallEvent(1_500_000_000, 900_000_000, "a"),
            FallEvent(1_900_000_000, 1_800_000_000, "a"),
            FallEvent(1_000_000_000, 700_000_000, "b"),
            FallEvent(8_000_000_000, 7_000_000_000, "a"),
        ]

        report = evaluate_fall_events(
            expected,
            events,
            negative_exposure_hours=2.0,
            tolerance_ns=1_000_000_000,
        )

        self.assertEqual((report.true_positives, report.false_positives, report.false_negatives), (2, 2, 1))
        self.assertAlmostEqual(report.precision, 0.5)
        self.assertAlmostEqual(report.recall, 2 / 3)
        self.assertEqual(report.delays_s, (0.0, 0.5))
        self.assertEqual(report.false_alarms_per_hour, 1.0)

    def test_zero_negative_exposure_does_not_invent_false_alarm_rate(self):
        report = evaluate_fall_events(
            [],
            [FallEvent(1, 0, "a")],
            negative_exposure_hours=0.0,
            tolerance_ns=10,
        )

        self.assertIsNone(report.false_alarms_per_hour)
        self.assertEqual(report.false_positives, 1)

    def test_rejects_invalid_exposure_or_tolerance(self):
        with self.assertRaises(ValueError):
            evaluate_fall_events([], [], negative_exposure_hours=-1, tolerance_ns=0)
        with self.assertRaises(ValueError):
            evaluate_fall_events([], [], negative_exposure_hours=0, tolerance_ns=-1)


def synthetic_detection(points, bbox):
    indices = ((5, 11, 13, 15), (6, 12, 14, 16))
    coordinates = [(50, 10) for _ in range(17)]
    for side in indices:
        for index, (x, y) in zip(side, points):
            coordinates[index] = (x, y)
    keypoints = tuple(Keypoint(x, y, 0.9) for x, y in coordinates)
    return Detection(
        bbox=tuple(float(value) for value in bbox),
        confidence=0.9,
        keypoints=keypoints,
    )


if __name__ == "__main__":
    unittest.main()
