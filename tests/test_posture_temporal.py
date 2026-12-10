import unittest

from entrega_v2.contracts import Detection, Keypoint
from entrega_v2.reglas.clasificador_postura import Posture
from entrega_v2.reglas.seguimiento_postura import (
    PostureStabilizer,
    SinglePersonTracker,
)


def detection(box):
    x1, y1, x2, y2 = box
    points = tuple(Keypoint((x1 + x2) / 2, (y1 + y2) / 2, 0.9) for _ in range(17))
    return Detection(box, 0.9, points)


class SinglePersonTrackerTest(unittest.TestCase):
    def test_requires_both_overlap_and_scale_normalized_center_continuity(self):
        tracker = SinglePersonTracker(min_iou=0.1, max_center_shift=0.5)

        first = tracker.update([detection((0, 0, 100, 200))], event_ns=1, session_id="a")
        continuous = tracker.update(
            [detection((10, 0, 110, 200))], event_ns=2, session_id="a"
        )
        changed = tracker.update(
            [detection((120, 0, 220, 200))], event_ns=3, session_id="a"
        )

        self.assertFalse(first.continuous)
        self.assertTrue(continuous.continuous)
        self.assertFalse(changed.continuous)
        self.assertEqual(changed.reason, "asociacion_rechazada")

    def test_multiple_or_missing_detections_break_continuity(self):
        tracker = SinglePersonTracker()
        person = detection((0, 0, 100, 200))
        tracker.update([person], event_ns=1, session_id="a")

        missing = tracker.update([], event_ns=2, session_id="a")
        reacquired = tracker.update([person], event_ns=3, session_id="a")
        ambiguous = tracker.update([person, person], event_ns=4, session_id="a")

        self.assertIsNone(missing.detection)
        self.assertEqual(missing.reason, "sin_deteccion")
        self.assertFalse(reacquired.continuous)
        self.assertIsNone(ambiguous.detection)
        self.assertEqual(ambiguous.reason, "multiples_detecciones")

    def test_gap_and_session_change_start_new_continuity(self):
        tracker = SinglePersonTracker(max_gap_ns=100)
        person = detection((0, 0, 100, 200))
        tracker.update([person], event_ns=1, session_id="a")

        after_gap = tracker.update([person], event_ns=102, session_id="a")
        new_session = tracker.update([person], event_ns=103, session_id="b")

        self.assertFalse(after_gap.continuous)
        self.assertEqual(after_gap.reason, "hueco_temporal")
        self.assertFalse(new_session.continuous)
        self.assertEqual(new_session.reason, "sesion_nueva")

    def test_non_monotonic_timestamp_is_rejected_and_resets_history(self):
        tracker = SinglePersonTracker()
        person = detection((0, 0, 100, 200))
        tracker.update([person], event_ns=10, session_id="a")

        invalid = tracker.update([person], event_ns=9, session_id="a")
        fresh = tracker.update([person], event_ns=11, session_id="a")

        self.assertIsNone(invalid.detection)
        self.assertEqual(invalid.reason, "timestamp_no_monotono")
        self.assertFalse(fresh.continuous)


class PostureStabilizerTest(unittest.TestCase):
    def test_confirms_only_after_causal_persistence_duration(self):
        stabilizer = PostureStabilizer(confirmation_ns=300)

        first = stabilizer.update(Posture.STANDING, event_ns=10, session_id="a")
        before = stabilizer.update(Posture.STANDING, event_ns=309, session_id="a")
        confirmed = stabilizer.update(Posture.STANDING, event_ns=310, session_id="a")

        self.assertEqual(first.posture, Posture.UNKNOWN)
        self.assertEqual(before.posture, Posture.UNKNOWN)
        self.assertEqual(confirmed.posture, Posture.STANDING)

    def test_unknown_and_long_gap_clear_candidate_without_reusing_old_label(self):
        stabilizer = PostureStabilizer(confirmation_ns=100, max_gap_ns=50)
        stabilizer.update(Posture.STANDING, event_ns=10, session_id="a")

        unknown = stabilizer.update(Posture.UNKNOWN, event_ns=20, session_id="a")
        after_gap = stabilizer.update(Posture.STANDING, event_ns=100, session_id="a")

        self.assertEqual(unknown.posture, Posture.UNKNOWN)
        self.assertEqual(unknown.reason, "pose_no_fiable")
        self.assertEqual(after_gap.posture, Posture.UNKNOWN)
        self.assertEqual(after_gap.reason, "hueco_temporal")

    def test_pose_change_restarts_confirmation_and_session_resets_history(self):
        stabilizer = PostureStabilizer(confirmation_ns=100)
        stabilizer.update(Posture.STANDING, event_ns=10, session_id="a")
        changed = stabilizer.update(Posture.SITTING, event_ns=50, session_id="a")
        confirmed = stabilizer.update(Posture.SITTING, event_ns=150, session_id="a")
        new_session = stabilizer.update(Posture.SITTING, event_ns=160, session_id="b")

        self.assertEqual(changed.posture, Posture.UNKNOWN)
        self.assertEqual(confirmed.posture, Posture.SITTING)
        self.assertEqual(new_session.posture, Posture.UNKNOWN)
        self.assertEqual(new_session.reason, "sesion_nueva")

    def test_non_monotonic_timestamp_rejects_sample_and_resets_candidate(self):
        stabilizer = PostureStabilizer(confirmation_ns=100)
        stabilizer.update(Posture.STANDING, event_ns=10, session_id="a")

        invalid = stabilizer.update(Posture.STANDING, event_ns=9, session_id="a")

        self.assertEqual(invalid.posture, Posture.UNKNOWN)
        self.assertEqual(invalid.reason, "timestamp_no_monotono")


if __name__ == "__main__":
    unittest.main()
