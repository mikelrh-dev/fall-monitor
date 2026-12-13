"""S27/F3: experimental conditional lying confirmation (S-E flag).

The detector extends the effective lying-confirmation time only for
candidates whose activation source is recumbent and/or that had no prior
upright sample observed in the motion window. Off by default.
"""

import unittest

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import FallRuleSettings
from fallmonitor.reglas.evento_caida import FallDetector, FallStatus, MotionSample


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


def recumbent_sequence(detector):
    """LYING high, LYING dropped (activates recumbent at 1.25s), then LYING."""
    detector.update(sample(1_000_000_000, Posture.LYING, hip_y=100.0))
    activated = detector.update(sample(1_250_000_000, Posture.LYING, hip_y=220.0))
    updates = {}
    for event_ns in (1_500_000_000, 1_750_000_000, 2_000_000_000):
        updates[event_ns] = detector.update(
            sample(event_ns, Posture.LYING, hip_y=220.0)
        )
    return activated, updates


def motion_sequence(detector):
    """STANDING, LYING dropped (activates motion at 1.25s), then LYING."""
    detector.update(sample(1_000_000_000, Posture.STANDING))
    activated = detector.update(
        sample(
            1_250_000_000,
            Posture.LYING,
            hip_y=140.0,
            shoulder_y=100.0,
            trunk_angle_deg=60.0,
            person_height_px=70.0,
        )
    )
    updates = {}
    for event_ns in (1_500_000_000, 1_750_000_000, 2_000_000_000):
        updates[event_ns] = detector.update(
            sample(
                event_ns,
                Posture.LYING,
                hip_y=140.0,
                shoulder_y=100.0,
                trunk_angle_deg=60.0,
                person_height_px=70.0,
            )
        )
    return activated, updates


class TestConfirmacionCondicionadaS27(unittest.TestCase):
    def test_defaults_desactivados(self):
        settings = FallRuleSettings()
        self.assertFalse(settings.conditional_confirmation_enabled)
        self.assertEqual(settings.conditional_confirmation_extra_ns, 0)
        self.assertFalse(settings.conditional_confirmation_on_recumbent)
        self.assertFalse(settings.conditional_confirmation_on_no_prior_upright)

    def test_recumbent_flag_retrasa_confirmacion(self):
        # Baseline (confirmation 500 ms from 1.25s) confirms at 1.75s.
        # With +250 ms for recumbent it must confirm at 2.0s instead.
        detector = FallDetector(
            recumbent_activation_enabled=True,
            conditional_confirmation_enabled=True,
            conditional_confirmation_extra_ns=250_000_000,
            conditional_confirmation_on_recumbent=True,
        )
        activated, updates = recumbent_sequence(detector)
        self.assertEqual(activated.status, FallStatus.CANDIDATE)
        self.assertIsNot(updates[1_750_000_000].status, FallStatus.CONFIRMED)
        self.assertEqual(
            updates[2_000_000_000].status, FallStatus.CONFIRMED
        )
        self.assertIsNotNone(updates[2_000_000_000].event)

    def test_sin_flag_recumbent_confirma_en_su_momento(self):
        detector = FallDetector(recumbent_activation_enabled=True)
        _, updates = recumbent_sequence(detector)
        self.assertEqual(
            updates[1_750_000_000].status, FallStatus.CONFIRMED
        )

    def test_no_prior_upright_aplica_a_recumbent(self):
        detector = FallDetector(
            recumbent_activation_enabled=True,
            conditional_confirmation_enabled=True,
            conditional_confirmation_extra_ns=250_000_000,
            conditional_confirmation_on_no_prior_upright=True,
        )
        _, updates = recumbent_sequence(detector)
        self.assertIsNot(updates[1_750_000_000].status, FallStatus.CONFIRMED)
        self.assertEqual(updates[2_000_000_000].status, FallStatus.CONFIRMED)

    def test_motion_con_erecto_previo_no_se_retrasa(self):
        # Motion activation has a prior STANDING sample and a non-recumbent
        # source: neither condition applies, baseline timing stands.
        detector = FallDetector(
            conditional_confirmation_enabled=True,
            conditional_confirmation_extra_ns=250_000_000,
            conditional_confirmation_on_recumbent=True,
            conditional_confirmation_on_no_prior_upright=True,
        )
        activated, updates = motion_sequence(detector)
        self.assertEqual(activated.status, FallStatus.CANDIDATE)
        self.assertEqual(
            updates[1_750_000_000].status, FallStatus.CONFIRMED
        )

    def test_extra_negativo_rechazado(self):
        with self.assertRaises(ValueError):
            FallDetector(conditional_confirmation_extra_ns=-1)
        with self.assertRaises(ValueError):
            FallRuleSettings(conditional_confirmation_extra_ns=-1)


if __name__ == "__main__":
    unittest.main()
