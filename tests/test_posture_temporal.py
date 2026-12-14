import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import TrackingRuleSettings
from fallmonitor.reglas.seguimiento_postura import (
    MultiPersonTracker,
    PostureStabilizer,
    SinglePersonTracker,
)


def detection(box):
    x1, y1, x2, y2 = box
    points = tuple(Keypoint((x1 + x2) / 2, (y1 + y2) / 2, 0.9) for _ in range(17))
    return Detection(box, 0.9, points)


def detection_with_body_confidence(box, body_confidence):
    x1, y1, x2, y2 = box
    body_indices = {5, 6, 11, 12, 13, 14, 15, 16}
    points = tuple(
        Keypoint(
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            body_confidence if index in body_indices else 0.1,
        )
        for index in range(17)
    )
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

    def test_ignores_secondary_detection_without_enough_reliable_body_keypoints(self):
        tracker = SinglePersonTracker()
        person = detection((100, 0, 200, 200))
        partial_edge_detection = detection_with_body_confidence(
            (0, 20, 38, 90), 0.3
        )

        first = tracker.update(
            [partial_edge_detection, person], event_ns=0, session_id="clip"
        )
        next_frame = tracker.update(
            [person, partial_edge_detection],
            event_ns=100_000_000,
            session_id="clip",
        )

        self.assertIs(first.detection, person)
        self.assertFalse(first.continuous)
        self.assertIs(next_frame.detection, person)
        self.assertTrue(next_frame.continuous)

    def test_abstains_when_multiple_detections_have_plausible_body_poses(self):
        tracker = SinglePersonTracker()

        result = tracker.update(
            [detection((0, 0, 100, 200)), detection((200, 0, 300, 200))],
            event_ns=0,
            session_id="clip",
        )

        self.assertIsNone(result.detection)
        self.assertEqual(result.reason, "multiples_detecciones")


class MultiPersonTrackerTest(unittest.TestCase):
    def test_keeps_person_ids_when_detection_order_changes(self):
        tracker = MultiPersonTracker()
        left = detection((0, 0, 100, 200))
        right = detection((300, 0, 400, 200))
        first = tracker.update([left, right], event_ns=0, session_id="clip")
        ids_by_x = {
            observation.detection.bbox[0]: observation.track_id
            for observation in first
        }

        updates = tracker.update(
            [detection((305, 0, 405, 200)), detection((5, 0, 105, 200))],
            event_ns=100_000_000,
            session_id="clip",
        )

        self.assertEqual(
            {
                observation.detection.bbox[0]: observation.track_id
                for observation in updates
            },
            {5: ids_by_x[0], 305: ids_by_x[300]},
        )
        self.assertTrue(all(observation.continuous for observation in updates))

    def test_brief_miss_keeps_identity_but_expired_track_gets_new_id(self):
        tracker = MultiPersonTracker(
            settings=TrackingRuleSettings(max_gap_ns=200_000_000)
        )
        person = detection((0, 0, 100, 200))
        first = tracker.update([person], event_ns=0, session_id="clip")[0]
        self.assertEqual(tracker.update([], event_ns=100_000_000, session_id="clip"), ())

        reacquired = tracker.update(
            [detection((5, 0, 105, 200))], event_ns=150_000_000, session_id="clip"
        )[0]
        self.assertEqual(reacquired.track_id, first.track_id)
        self.assertEqual(reacquired.hits, 2)

        replacement = tracker.update(
            [person], event_ns=400_000_001, session_id="clip"
        )[0]
        self.assertNotEqual(replacement.track_id, first.track_id)

    def test_pose_eligibility_filters_unreliable_detection(self):
        tracker = MultiPersonTracker(
            settings=TrackingRuleSettings(pose_eligibility_enabled=True)
        )
        reliable = detection((100, 0, 200, 200))
        unreliable = detection_with_body_confidence((0, 0, 40, 100), 0.1)

        updates = tracker.update(
            [unreliable, reliable], event_ns=0, session_id="clip"
        )

        self.assertEqual(len(updates), 1)
        self.assertIs(updates[0].detection, reliable)

class SinglePersonTrackerAdditionalTest(unittest.TestCase):
    def test_dominant_bootstrap_selects_clearly_larger_candidate(self):
        tracker = SinglePersonTracker(
            settings=TrackingRuleSettings(bootstrap_selection_mode="dominant")
        )
        subject = detection((500, 100, 1400, 700))
        edge_fragment = detection((0, 100, 120, 500))

        result = tracker.update(
            [edge_fragment, subject], event_ns=0, session_id="clip"
        )

        self.assertIs(result.detection, subject)
        self.assertFalse(result.continuous)

    def test_dominant_bootstrap_abstains_when_candidates_are_comparable(self):
        tracker = SinglePersonTracker(
            settings=TrackingRuleSettings(bootstrap_selection_mode="dominant")
        )

        result = tracker.update(
            [detection((0, 0, 100, 200)), detection((200, 0, 300, 200))],
            event_ns=0,
            session_id="clip",
        )

        self.assertIsNone(result.detection)
        self.assertEqual(result.reason, "multiples_detecciones")

    def test_dominant_bootstrap_honors_configured_margin(self):
        tracker = SinglePersonTracker(
            settings=TrackingRuleSettings(
                bootstrap_selection_mode="dominant",
                bootstrap_dominance_ratio=2.0,
            )
        )
        first = detection((0, 0, 100, 200))
        second = detection((200, 0, 340, 200))

        result = tracker.update([first, second], event_ns=0, session_id="clip")

        self.assertIsNone(result.detection)
        self.assertEqual(result.reason, "multiples_detecciones")

    def test_keeps_the_unique_previous_target_among_multiple_plausible_poses(self):
        tracker = SinglePersonTracker()
        previous_person = detection((100, 0, 200, 200))
        tracked_person = detection((105, 0, 205, 200))
        other_person = detection((400, 0, 500, 200))
        tracker.update([previous_person], event_ns=0, session_id="clip")

        result = tracker.update(
            [other_person, tracked_person],
            event_ns=100_000_000,
            session_id="clip",
        )

        self.assertIs(result.detection, tracked_person)
        self.assertTrue(result.continuous)

    def test_association_ablation_abstains_instead_of_linking_multiple_candidates(self):
        tracker = SinglePersonTracker(
            settings=TrackingRuleSettings(association_enabled=False)
        )
        previous_person = detection((100, 0, 200, 200))
        tracked_person = detection((105, 0, 205, 200))
        other_person = detection((400, 0, 500, 200))
        tracker.update([previous_person], event_ns=0, session_id="clip")

        result = tracker.update(
            [other_person, tracked_person],
            event_ns=100_000_000,
            session_id="clip",
        )

        self.assertIsNone(result.detection)
        self.assertEqual(result.reason, "multiples_detecciones")

    def test_quality_ablation_does_not_discard_weak_secondary_detection(self):
        tracker = SinglePersonTracker(
            settings=TrackingRuleSettings(pose_eligibility_enabled=False)
        )
        result = tracker.update(
            [
                detection((100, 0, 200, 200)),
                detection_with_body_confidence((0, 20, 38, 90), 0.3),
            ],
            event_ns=0,
            session_id="clip",
        )

        self.assertIsNone(result.detection)
        self.assertEqual(result.reason, "multiples_detecciones")

    def test_configured_max_gap_accepts_true_two_fps_interval(self):
        tracker = SinglePersonTracker(max_gap_ns=500_000_000)
        person = detection((0, 0, 100, 200))

        tracker.update([person], event_ns=0, session_id="clip")
        next_frame = tracker.update(
            [person], event_ns=500_000_000, session_id="clip"
        )

        self.assertTrue(next_frame.continuous)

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

    def test_transient_unknown_and_posture_change_keep_last_stable_posture(self):
        stabilizer = PostureStabilizer(confirmation_ns=100, max_gap_ns=150)
        stabilizer.update(Posture.STANDING, event_ns=10, session_id="a")
        stable = stabilizer.update(Posture.STANDING, event_ns=110, session_id="a")
        transient_unknown = stabilizer.update(
            Posture.UNKNOWN, event_ns=120, session_id="a"
        )
        pending_change = stabilizer.update(
            Posture.SITTING, event_ns=130, session_id="a"
        )
        confirmed_change = stabilizer.update(
            Posture.SITTING, event_ns=230, session_id="a"
        )

        self.assertEqual(stable.posture, Posture.STANDING)
        self.assertEqual(transient_unknown.posture, Posture.STANDING)
        self.assertEqual(transient_unknown.raw_posture, Posture.UNKNOWN)
        self.assertEqual(pending_change.posture, Posture.STANDING)
        self.assertEqual(pending_change.raw_posture, Posture.SITTING)
        self.assertEqual(confirmed_change.posture, Posture.SITTING)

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
