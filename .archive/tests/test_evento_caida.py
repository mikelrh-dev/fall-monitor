import unittest

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.evento_caida import (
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

    def test_recovery_larga_no_rearma_con_flicker_erguido(self):
        # Con recovery_ns=2s (perfil acumulativo), un flicker erguido de
        # 1,75s tras la confirmación NO rearma: sigue enlatado y no puede
        # reconfirmar la misma caída (duplicados en chute01).
        detector = FallDetector(recovery_ns=2_000_000_000)
        _, confirmed = fall_sequence(detector)
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertEqual(
            detector.update(sample(2_000_000_000, Posture.STANDING)).status,
            FallStatus.CONFIRMED,
        )
        for ts in range(2_250_000_000, 4_000_000_000, 250_000_000):
            update = detector.update(sample(ts, Posture.STANDING))
            self.assertEqual(update.status, FallStatus.CONFIRMED)
            self.assertIsNone(update.event)
        rearmed = detector.update(sample(4_250_000_000, Posture.STANDING))
        self.assertEqual(rearmed.status, FallStatus.NORMAL)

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

    def test_candidate_trace_paired_activation_and_confirmation(self):
        from fallmonitor.reglas.evento_caida import CandidateTrace

        detector = FallDetector()
        candidate, confirmed = fall_sequence(detector)

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)
        self.assertIsNone(candidate.reason)
        trace = candidate.candidate_trace
        self.assertIsInstance(trace, CandidateTrace)
        self.assertEqual(trace.activation_source, "paired_vertical")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)
        self.assertEqual(trace.lying_since_ns, 1_250_000_000)
        self.assertEqual(trace.event_ns, 1_250_000_000)
        self.assertEqual(trace.candidate_elapsed_ns, 0)
        self.assertAlmostEqual(trace.descent_ratio, 0.4)
        self.assertAlmostEqual(trace.shoulder_speed_ratio, 2.0)
        self.assertAlmostEqual(trace.trunk_rotation_deg, 50.0)
        self.assertAlmostEqual(trace.compression_ratio, 0.3)
        self.assertTrue(trace.descent_fired)
        self.assertTrue(trace.shoulder_speed_fired)
        self.assertTrue(trace.trunk_rotation_fired)
        self.assertTrue(trace.compression_fired)
        self.assertTrue(trace.posture_cue_fired)
        self.assertEqual(trace.min_descent_ratio, 0.18)
        self.assertEqual(trace.min_shoulder_speed_ratio_per_s, 0.35)
        self.assertEqual(trace.min_trunk_rotation_deg, 30.0)
        self.assertEqual(trace.min_compression_ratio, 0.30)
        self.assertEqual(trace.recumbent_min_descent_ratio, 0.6)
        self.assertTrue(trace.require_posture_cue)
        self.assertIsNone(trace.pose_gap_start_ns)
        self.assertEqual(trace.candidate_outcome, "activado")

        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)
        self.assertIsInstance(confirmed.event, FallEvent)
        self.assertEqual(confirmed.event.onset_estimate_ns, 1_000_000_000)
        self.assertEqual(confirmed.event.event_ns, 1_750_000_000)
        self.assertIsNone(confirmed.reason)
        confirmed_trace = confirmed.candidate_trace
        self.assertIsNotNone(confirmed_trace)
        self.assertEqual(confirmed_trace.candidate_outcome, "confirmado")
        self.assertEqual(confirmed_trace.event_ns, 1_750_000_000)
        self.assertEqual(confirmed_trace.candidate_elapsed_ns, 500_000_000)
        self.assertEqual(confirmed_trace.onset_ns, 1_000_000_000)
        self.assertEqual(confirmed_trace.candidate_start_ns, 1_250_000_000)
        self.assertEqual(confirmed_trace.activation_source, "paired_vertical")
        self.assertTrue(confirmed_trace.descent_fired)
        self.assertTrue(confirmed_trace.shoulder_speed_fired)

    def test_candidate_trace_descent_only_single_cue(self):
        detector = FallDetector(motion_activation_mode="single_vertical_cue")
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=50.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)
        self.assertIsNone(candidate.reason)
        trace = candidate.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.activation_source, "single_vertical_cue")
        self.assertAlmostEqual(trace.descent_ratio, 0.4)
        self.assertAlmostEqual(trace.shoulder_speed_ratio, 0.0)
        self.assertTrue(trace.descent_fired)
        self.assertFalse(trace.shoulder_speed_fired)

    def test_candidate_trace_shoulder_only_single_cue(self):
        detector = FallDetector(motion_activation_mode="single_vertical_cue")
        detector.update(sample(1_000_000_000, Posture.STANDING))
        candidate = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=100.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)
        self.assertIsNone(candidate.reason)
        trace = candidate.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.activation_source, "single_vertical_cue")
        self.assertAlmostEqual(trace.descent_ratio, 0.0)
        self.assertAlmostEqual(trace.shoulder_speed_ratio, 2.0)
        self.assertFalse(trace.descent_fired)
        self.assertTrue(trace.shoulder_speed_fired)

    def test_descenso_lento_no_activa_con_min_descent_005(self):
        # Transición voluntaria lenta (estilo ADL_01): descenso 0,03 de la
        # altura sin velocidad de hombro. Con el umbral 0,05 del perfil
        # experimental no debe activarse candidata.
        detector = FallDetector(
            motion_activation_mode="single_vertical_cue",
            require_posture_cue=False,
            min_descent_ratio=0.05,
        )
        detector.update(sample(1_000_000_000, Posture.STANDING))
        resultado = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=103.0,
                shoulder_y=51.0,
            )
        )

        self.assertEqual(resultado.status, FallStatus.NORMAL)
        self.assertIsNone(resultado.event)

    def test_descenso_lento_si_activa_con_min_descent_001(self):
        # Control: el mismo descenso sí activa con el umbral 0,01 del visor.
        detector = FallDetector(
            motion_activation_mode="single_vertical_cue",
            require_posture_cue=False,
            min_descent_ratio=0.01,
        )
        detector.update(sample(1_000_000_000, Posture.STANDING))
        resultado = detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=103.0,
                shoulder_y=51.0,
            )
        )

        self.assertEqual(resultado.status, FallStatus.CANDIDATE)
        self.assertIsNone(resultado.event)

    def test_candidate_trace_recumbent_activation(self):
        detector = FallDetector(recumbent_activation_enabled=True)
        detector.update(sample(1_000_000_000, Posture.LYING, hip_y=100.0))
        candidate = detector.update(
            sample(1_250_000_000, Posture.LYING, hip_y=220.0)
        )

        self.assertEqual(candidate.status, FallStatus.CANDIDATE)
        self.assertIsNone(candidate.event)
        self.assertIsNone(candidate.reason)
        trace = candidate.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.activation_source, "recumbent")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)
        self.assertAlmostEqual(trace.descent_ratio, 2.0)
        self.assertIsNone(trace.shoulder_speed_ratio)
        self.assertIsNone(trace.trunk_rotation_deg)
        self.assertIsNone(trace.compression_ratio)
        self.assertIsNone(trace.descent_fired)
        self.assertIsNone(trace.shoulder_speed_fired)
        self.assertIsNone(trace.trunk_rotation_fired)
        self.assertIsNone(trace.compression_fired)
        self.assertIsNone(trace.posture_cue_fired)
        self.assertEqual(trace.recumbent_min_descent_ratio, 0.6)
        self.assertEqual(trace.candidate_outcome, "activado")

    def test_candidate_trace_posture_gate_blocked_and_with_cue(self):
        blocked = FallDetector(
            motion_activation_mode="single_vertical_cue",
            min_trunk_rotation_deg=90.0,
            min_compression_ratio=0.9,
        )
        blocked.update(sample(1_000_000_000, Posture.STANDING))
        blocked_result = blocked.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=10.0,
                person_height_px=95.0,
            )
        )

        self.assertEqual(blocked_result.status, FallStatus.NORMAL)
        self.assertIsNone(blocked_result.event)
        self.assertIsNone(blocked_result.candidate_trace)

        with_cue = FallDetector(
            motion_activation_mode="single_vertical_cue",
            min_trunk_rotation_deg=90.0,
            min_compression_ratio=0.9,
        )
        with_cue.update(sample(1_000_000_000, Posture.STANDING))
        cue_result = with_cue.update(
            sample(
                1_300_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=100.0,
                person_height_px=95.0,
            )
        )

        self.assertEqual(cue_result.status, FallStatus.CANDIDATE)
        self.assertIsNone(cue_result.event)
        self.assertIsNotNone(cue_result.candidate_trace)
        self.assertTrue(cue_result.candidate_trace.posture_cue_fired)
        self.assertTrue(cue_result.candidate_trace.trunk_rotation_fired)
        self.assertTrue(cue_result.candidate_trace.require_posture_cue)

    def test_candidate_trace_timeout_expiry_keeps_onset_and_start(self):
        detector = FallDetector(max_gap_ns=5_000_000_000)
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
        self.assertEqual(candidate.status, FallStatus.CANDIDATE)

        expired = detector.update(
            sample(
                3_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        self.assertEqual(expired.status, FallStatus.NORMAL)
        self.assertEqual(expired.reason, "candidato_caducado")
        self.assertIsNone(expired.event)
        trace = expired.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.candidate_outcome, "candidato_caducado")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)
        self.assertEqual(trace.event_ns, 3_500_000_000)
        self.assertEqual(trace.candidate_elapsed_ns, 2_250_000_000)

    def test_candidate_trace_recovery_reset_zero_tolerance(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        recovered = detector.update(sample(1_500_000_000, Posture.STANDING))

        self.assertEqual(recovered.status, FallStatus.NORMAL)
        self.assertEqual(recovered.reason, "recuperacion_observada")
        self.assertIsNone(recovered.event)
        trace = recovered.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.candidate_outcome, "recuperacion_observada")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)
        self.assertEqual(trace.candidate_elapsed_ns, 250_000_000)

    def test_candidate_trace_unknown_clear_without_tolerance(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        cleared = detector.update(sample(1_500_000_000, Posture.UNKNOWN))

        self.assertEqual(cleared.status, FallStatus.NORMAL)
        self.assertEqual(cleared.reason, "pose_no_fiable")
        self.assertIsNone(cleared.event)
        trace = cleared.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.candidate_outcome, "pose_no_fiable")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)

    def test_candidate_trace_gap_preservation_via_observe_missing(self):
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
        activation_trace = candidate.candidate_trace
        self.assertIsNotNone(activation_trace)

        gap = detector.observe_missing(
            event_ns=1_425_000_000, session_id="session-a"
        )

        self.assertIsNotNone(gap)
        self.assertEqual(gap.status, FallStatus.CANDIDATE)
        self.assertEqual(gap.reason, "pose_no_fiable")
        self.assertIsNone(gap.event)
        gap_trace = gap.candidate_trace
        self.assertIsNotNone(gap_trace)
        self.assertEqual(
            (
                gap_trace.activation_source,
                gap_trace.onset_ns,
                gap_trace.candidate_start_ns,
                gap_trace.lying_since_ns,
                gap_trace.descent_ratio,
                gap_trace.shoulder_speed_ratio,
                gap_trace.trunk_rotation_deg,
                gap_trace.compression_ratio,
                gap_trace.descent_fired,
                gap_trace.shoulder_speed_fired,
                gap_trace.trunk_rotation_fired,
                gap_trace.compression_fired,
                gap_trace.posture_cue_fired,
            ),
            (
                activation_trace.activation_source,
                activation_trace.onset_ns,
                activation_trace.candidate_start_ns,
                activation_trace.lying_since_ns,
                activation_trace.descent_ratio,
                activation_trace.shoulder_speed_ratio,
                activation_trace.trunk_rotation_deg,
                activation_trace.compression_ratio,
                activation_trace.descent_fired,
                activation_trace.shoulder_speed_fired,
                activation_trace.trunk_rotation_fired,
                activation_trace.compression_fired,
                activation_trace.posture_cue_fired,
            ),
        )
        self.assertEqual(gap_trace.pose_gap_start_ns, 1_425_000_000)
        self.assertEqual(gap_trace.event_ns, 1_425_000_000)
        self.assertEqual(gap_trace.candidate_outcome, "pose_no_fiable")

    def test_candidate_trace_unknown_duration_fallthrough(self):
        detector = FallDetector(candidate_unknown_tolerance_ns=200_000_000)
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
        detector.update(sample(1_375_000_000, Posture.UNKNOWN))

        # The unknown stretch now exceeds the tolerance: the candidate is
        # cleared and this standing sample activates nothing new, so the
        # fall-through NORMAL carries the cleared candidate's trace.
        result = detector.update(sample(1_625_000_000, Posture.STANDING))

        self.assertEqual(result.status, FallStatus.NORMAL)
        self.assertIsNone(result.reason)
        self.assertIsNone(result.event)
        trace = result.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.candidate_outcome, "pose_no_fiable")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)
        self.assertEqual(trace.candidate_elapsed_ns, 375_000_000)

    def test_candidate_trace_session_change_keeps_trace_snapshot(self):
        detector = FallDetector()
        detector.update(sample(1_000_000_000, Posture.STANDING))
        detector.update(
            sample(
                1_250_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )

        changed = detector.update(
            sample(
                1_500_000_000,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
                session_id="session-b",
            )
        )

        self.assertEqual(changed.status, FallStatus.NORMAL)
        self.assertEqual(changed.reason, "sesion_nueva")
        self.assertIsNone(changed.event)
        trace = changed.candidate_trace
        self.assertIsNotNone(trace)
        self.assertEqual(trace.candidate_outcome, "sesion_nueva")
        self.assertEqual(trace.onset_ns, 1_000_000_000)
        self.assertEqual(trace.candidate_start_ns, 1_250_000_000)

    def test_candidate_trace_gap_expiry_returning_none_stays_none(self):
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

        self.assertIsNotNone(
            detector.observe_missing(event_ns=1_425_000_000, session_id="session-a")
        )
        # Gap expiry invents no update and no trace: the return stays None.
        self.assertIsNone(
            detector.observe_missing(event_ns=1_675_000_000, session_id="session-a")
        )


if __name__ == "__main__":
    unittest.main()
