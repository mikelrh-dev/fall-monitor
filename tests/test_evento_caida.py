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


if __name__ == "__main__":
    unittest.main()
