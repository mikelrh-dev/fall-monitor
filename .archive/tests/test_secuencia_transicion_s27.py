"""S27/F4: experimental transition-sequence confirmation (S-B flag).

When enabled, a candidate confirms from accumulated raw LYING samples
inside the candidate window (count + span) instead of requiring LYING
continuity since the first lying sample. Samples during absences are
never invented: only real LYING MotionSamples accumulate. Off by default.
"""

import unittest

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import FallRuleSettings
from fallmonitor.reglas.evento_caida import FallDetector, FallStatus, MotionSample

S = 1_000_000_000


def sample(event_ns, posture, *, dropped=False, session_id="session-a"):
    if dropped:
        return MotionSample(
            event_ns=event_ns,
            session_id=session_id,
            posture=posture,
            hip_y=140.0,
            shoulder_y=100.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
            torso_length_px=60.0,
        )
    return MotionSample(
        event_ns=event_ns,
        session_id=session_id,
        posture=posture,
        hip_y=100.0,
        shoulder_y=50.0,
        trunk_angle_deg=10.0,
        person_height_px=100.0,
        torso_length_px=60.0,
    )


def interrupted_sequence(detector):
    """Activate (LYING dropped), one more LYING, UNKNOWN, then LYING x3.

    Absolute times (s): stand 1.0, activate 1.25, lying 1.5, unknown 1.75,
    lying 2.0, lying 2.25, lying 2.5. Continuous continuity restarts at
    2.0, so baseline confirmation lands at 2.5; accumulated samples reach
    count=3/span=750ms already at 2.0.
    """
    detector.update(sample(1 * S, Posture.STANDING))
    detector.update(sample(1 * S + 250_000_000, Posture.LYING, dropped=True))
    detector.update(sample(1 * S + 500_000_000, Posture.LYING, dropped=True))
    detector.update(sample(1 * S + 750_000_000, Posture.UNKNOWN))
    updates = {}
    for offset in (1_000_000_000, 1_250_000_000, 1_500_000_000):
        updates[offset] = detector.update(
            sample(1 * S + offset, Posture.LYING, dropped=True)
        )
    return updates


def sequence_detector(**overrides):
    params = {
        "candidate_unknown_tolerance_ns": 500_000_000,
        "pose_gap_tolerance_ns": 1_000_000_000,
    }
    params.update(overrides)
    return FallDetector(**params)


class TestSecuenciaTransicionS27(unittest.TestCase):
    def test_defaults_desactivados(self):
        settings = FallRuleSettings()
        self.assertFalse(settings.transition_sequence_enabled)
        self.assertFalse(
            sequence_detector()._transition_sequence_enabled
        )

    def test_sin_flag_la_continuidad_manda(self):
        detector = sequence_detector()
        updates = interrupted_sequence(detector)
        self.assertIsNot(updates[1_000_000_000].status, FallStatus.CONFIRMED)
        self.assertIsNot(updates[1_250_000_000].status, FallStatus.CONFIRMED)
        self.assertEqual(updates[1_500_000_000].status, FallStatus.CONFIRMED)

    def test_con_flag_acumula_tras_interrupcion(self):
        detector = sequence_detector(
            transition_sequence_enabled=True,
            transition_min_lying_samples=3,
            transition_min_lying_span_ns=500_000_000,
        )
        updates = interrupted_sequence(detector)
        # Samples at 1.25 (activation), 1.5, 2.0: count=3, span=750ms.
        self.assertEqual(updates[1_000_000_000].status, FallStatus.CONFIRMED)
        self.assertIsNotNone(updates[1_000_000_000].event)

    def test_span_exigido_no_confirma_antes(self):
        detector = sequence_detector(
            transition_sequence_enabled=True,
            transition_min_lying_samples=2,
            transition_min_lying_span_ns=750_000_000,
        )
        updates = interrupted_sequence(detector)
        # Accumulated LYING samples: 1.25 (activation), 1.5, 2.0. Span
        # reaches the required 750 ms exactly at 2.0 (absolute 1S+1.0S).
        self.assertEqual(updates[1_000_000_000].status, FallStatus.CONFIRMED)

    def test_ausencias_no_inventan_muestras(self):
        detector = sequence_detector(
            transition_sequence_enabled=True,
            transition_min_lying_samples=2,
            transition_min_lying_span_ns=0,
        )
        detector.update(sample(1 * S, Posture.STANDING))
        detector.update(sample(1 * S + 250_000_000, Posture.LYING, dropped=True))
        for step in range(3):
            missing = detector.observe_missing(
                event_ns=1 * S + 375_000_000 + step * 125_000_000,
                session_id="session-a",
            )
            self.assertIsNotNone(missing)
            self.assertIsNone(missing.event)
            self.assertIsNot(missing.status, FallStatus.CONFIRMED)
        # Only the next real LYING sample completes the count of 2.
        confirmed = detector.update(
            sample(1 * S + 750_000_000, Posture.LYING, dropped=True)
        )
        self.assertEqual(confirmed.status, FallStatus.CONFIRMED)

    def test_validacion(self):
        with self.assertRaises(ValueError):
            FallDetector(transition_min_lying_samples=0)
        with self.assertRaises(ValueError):
            FallDetector(transition_min_lying_span_ns=-1)
        with self.assertRaises(ValueError):
            FallRuleSettings(transition_min_lying_samples=0)


if __name__ == "__main__":
    unittest.main()
