import unittest

from entrega_v2.reglas.clasificador_postura import Posture
from entrega_v2.reglas.evento_caida import (
    FallDetector,
    FallEvent,
    FallStatus,
    MotionSample,
)


def sample(
    event_ns,
    posture,
    *,
    hip_y=100.0,
    shoulder_y=50.0,
    trunk_angle_deg=10.0,
    person_height_px=100.0,
    torso_length_px=60.0,
    session_id="session-a",
):
    return MotionSample(
        event_ns=event_ns,
        session_id=session_id,
        posture=posture,
        hip_y=hip_y,
        shoulder_y=shoulder_y,
        trunk_angle_deg=trunk_angle_deg,
        person_height_px=person_height_px,
        torso_length_px=torso_length_px,
    )


def fall_sequence(detector):
    detector.update(sample(1_000_000_000, Posture.STANDING))
    candidate = detector.update(
        sample(
            1_250_000_000,
            Posture.LYING,
            hip_y=140.0,
            shoulder_y=100.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
        )
    )
    detector.update(
        sample(
            1_500_000_000,
            Posture.LYING,
            hip_y=140.0,
            shoulder_y=100.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
        )
    )
    confirmed = detector.update(
        sample(
            1_750_000_000,
            Posture.LYING,
            hip_y=140.0,
            shoulder_y=100.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
        )
    )
    return candidate, confirmed


class FallDetectorTest(unittest.TestCase):
    def test_confirms_motion_candidate_only_after_lying_persists(self):
        detector = FallDetector()

        candidate, confirmed = fall_sequence(detector)

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertIsInstance(confirmed.event, FallEvent)
        self.assertEqual(confirmed.event.onset_estimate_ns, 1_000_000_000)
        self.assertEqual(confirmed.event.event_ns, 1_750_000_000)

    def test_static_lying_without_preceding_motion_is_not_a_fall_event(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.LYING))
        update = detector.update(sample(2_000_000_000, Posture.LYING))

        self.assertEqual(update.status, FallStatus.NORMAL)
        self.assertIsNone(update.event)

    def test_single_vertical_motion_cue_can_activate_candidate_when_opted_in(self):
        default_detector = FallDetector()
        relaxed_detector = FallDetector(
            motion_activation_mode="single_vertical_cue"
        )
        standing = sample(1_000_000_000, Posture.STANDING)
        lying = sample(
            1_250_000_000,
            Posture.LYING,
            hip_y=140.0,
            shoulder_y=50.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
        )

        default_detector.update(standing)
        default_result = default_detector.update(lying)
        relaxed_detector.update(standing)
        relaxed_result = relaxed_detector.update(lying)

        self.assertEqual(default_result.status, FallStatus.NORMAL)
        self.assertEqual(relaxed_result.status, FallStatus.CANDIDATE)
        self.assertIsNone(relaxed_result.event)

    def test_sitting_to_lying_motion_can_start_a_candidate(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.SITTING))

        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)

    def test_fast_transition_to_sitting_does_not_confirm_as_fall(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.SITTING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        settled = detector.update(
            sample(
                1_500_000_000,
                Posture.SITTING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertEqual(settled.status, FallStatus.NORMAL)
        self.assertIsNone(settled.event)

    def test_recumbent_activation_requires_opt_in(self):
        default_detector = FallDetector()
        relaxed_detector = FallDetector(recumbent_activation_enabled=True)
        lying_high = sample(1_000_000_000, Posture.LYING, hip_y=100.0)
        lying_dropped = sample(1_250_000_000, Posture.LYING, hip_y=220.0)

        default_detector.update(lying_high)
        default_result = default_detector.update(lying_dropped)
        relaxed_detector.update(lying_high)
        relaxed_result = relaxed_detector.update(lying_dropped)

        self.assertEqual(default_result.status, FallStatus.NORMAL)
        self.assertEqual(relaxed_result.status, FallStatus.CANDIDATE)
        self.assertIsNone(relaxed_result.event)

    def test_recumbent_activation_ignores_small_hip_descent(self):
        detector = FallDetector(recumbent_activation_enabled=True)
        detector.update(sample(1_000_000_000, Posture.LYING, hip_y=100.0))

        result = detector.update(
            sample(1_250_000_000, Posture.LYING, hip_y=120.0)
        )

        self.assertEqual(result.status, FallStatus.NORMAL)
        self.assertIsNone(result.event)

    def test_recumbent_activation_confirms_after_sustained_lying(self):
        detector = FallDetector(recumbent_activation_enabled=True)
        detector.update(sample(1_000_000_000, Posture.LYING, hip_y=100.0))
        detector.update(sample(1_250_000_000, Posture.LYING, hip_y=220.0))
        for event_ns in (1_375_000_000, 1_500_000_000, 1_625_000_000):
            detector.update(sample(event_ns, Posture.LYING, hip_y=220.0))

        confirmed = detector.update(
            sample(1_750_000_000, Posture.LYING, hip_y=220.0)
        )

        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertIsInstance(confirmed.event, FallEvent)

    def test_emits_once_until_recovery_is_observed(self):
        detector = FallDetector(recovery_ns=300_000_000)
        _, confirmed = fall_sequence(detector)
        still_latched = detector.update(sample(2_000_000_000, Posture.STANDING))
        recovered = detector.update(sample(2_300_000_000, Posture.STANDING))
        still_normal = detector.update(sample(2_400_000_000, Posture.STANDING))

        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertEqual(still_latched.status, FallStatus.CONFIRMED)
        self.assertIsNone(still_latched.event)
        self.assertEqual(recovered.status, FallStatus.NORMAL)
        self.assertEqual(still_normal.status, FallStatus.NORMAL)
        self.assertIsNone(still_normal.event)

    def test_session_change_and_unknown_pose_clear_unconfirmed_candidate(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        unknown = detector.update(sample(1_600_000_000, Posture.UNKNOWN))
        new_session = detector.update(
            sample(1_700_000_000, Posture.LYING, session_id="session-b")
        )

        self.assertEqual(unknown.status, FallStatus.NORMAL)
        self.assertEqual(unknown.reason, "pose_no_fiable")
        self.assertEqual(new_session.status, FallStatus.NORMAL)
        self.assertEqual(new_session.reason, "sesion_nueva")

    def test_transient_unknown_does_not_discard_observed_motion_history(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))

        unknown = detector.update(sample(1_100_000_000, Posture.UNKNOWN))
        after_unknown = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        confirmed = detector.update(
            sample(
                1_750_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(unknown.status, FallStatus.NORMAL)
        self.assertEqual(unknown.reason, "pose_no_fiable")
        self.assertEqual(after_unknown.status, FallStatus.CANDIDATE)
        self.assertIsNone(after_unknown.event)
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertEqual(confirmed.event.onset_estimate_ns, 1_000_000_000)

    def test_candidate_survives_brief_unknown_without_counting_it_as_lying_time(self):
        detector = FallDetector(candidate_unknown_tolerance_ns=200_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        unknown = detector.update(sample(1_375_000_000, Posture.UNKNOWN))
        lying_again = detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        still_confirming = detector.update(
            sample(
                1_750_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        confirmed = detector.update(
            sample(
                2_000_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertEqual(unknown.status, FallStatus.CANDIDATE)
        self.assertEqual(lying_again.status, FallStatus.CANDIDATE)
        self.assertEqual(still_confirming.status, FallStatus.CANDIDATE)
        self.assertIsNone(still_confirming.event)
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertIsInstance(confirmed.event, FallEvent)
        self.assertEqual(confirmed.event.event_ns, 2_000_000_000)

    def test_candidate_survives_brief_sitting_without_counting_it_as_lying_time(self):
        detector = FallDetector(candidate_recovery_tolerance_ns=200_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        brief_sitting = detector.update(
            sample(
                1_375_000_000,
                Posture.SITTING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        lying_again = detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        still_confirming = detector.update(
            sample(
                1_750_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        confirmed = detector.update(
            sample(
                2_000_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertEqual(brief_sitting.status, FallStatus.CANDIDATE)
        self.assertEqual(lying_again.status, FallStatus.CANDIDATE)
        self.assertEqual(still_confirming.status, FallStatus.CANDIDATE)
        self.assertIsNone(still_confirming.event)
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertIsInstance(confirmed.event, FallEvent)
        self.assertEqual(confirmed.event.event_ns, 2_000_000_000)

    def test_invalid_time_gap_cancels_candidate_and_non_monotonic_time_resets(self):
        detector = FallDetector(max_gap_ns=400_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        gap = detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        invalid = detector.update(sample(1_400_000_000, Posture.LYING))

        self.assertEqual(gap.status, FallStatus.NORMAL)
        self.assertEqual(gap.reason, "hueco_temporal")
        self.assertEqual(invalid.status, FallStatus.NORMAL)
        self.assertEqual(invalid.reason, "timestamp_no_monotono")

    def test_pose_gap_tolerance_preserves_candidate_across_missing_frames(self):
        detector = FallDetector(pose_gap_tolerance_ns=300_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        self.assertEqual(candidate.status, FallStatus.CANDIDATE)

        first_gap = detector.observe_missing(
            event_ns=1_425_000_000, session_id="session-a"
        )
        second_gap = detector.observe_missing(
            event_ns=1_550_000_000, session_id="session-a"
        )
        self.assertIsNotNone(first_gap)
        self.assertEqual(first_gap.status, FallStatus.CANDIDATE)
        self.assertIsNotNone(second_gap)
        self.assertEqual(second_gap.status, FallStatus.CANDIDATE)
        self.assertTrue(detector.has_active_candidate)

        confirmed = detector.update(
            sample(
                1_800_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)

    def test_pose_gap_tolerance_does_not_extend_past_configured_window(self):
        detector = FallDetector(pose_gap_tolerance_ns=200_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        self.assertTrue(detector.has_active_candidate)

        # The gap keeps growing past the tolerance, so it must stop preserving.
        self.assertIsNotNone(
            detector.observe_missing(event_ns=1_425_000_000, session_id="session-a")
        )
        self.assertIsNone(
            detector.observe_missing(event_ns=1_675_000_000, session_id="session-a")
        )

    def test_pose_gap_tolerance_disabled_by_default(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        self.assertIsNone(
            detector.observe_missing(event_ns=1_425_000_000, session_id="session-a")
        )

    def test_require_posture_cue_false_activates_on_vertical_motion_alone(self):
        detector = FallDetector(
            motion_activation_mode="single_vertical_cue",
            min_trunk_rotation_deg=90.0,
            min_compression_ratio=0.9,
            require_posture_cue=False,
        )
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=10.0,
                person_height_px=95.0,
            )
        )
        self.assertEqual(candidate.status, FallStatus.CANDIDATE)

    def test_require_posture_cue_true_blocks_vertical_motion_without_rotation(self):
        detector = FallDetector(
            motion_activation_mode="single_vertical_cue",
            min_trunk_rotation_deg=90.0,
            min_compression_ratio=0.9,
        )
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=10.0,
                person_height_px=95.0,
            )
        )
        self.assertEqual(candidate.status, FallStatus.NORMAL)


if __name__ == "__main__":
    unittest.main()
