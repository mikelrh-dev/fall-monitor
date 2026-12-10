import unittest

from entrega_v2.contracts import Detection, Keypoint
from entrega_v2.reglas.clasificador_postura import Posture
from entrega_v2.reglas.evento_caida import FallStatus
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine


def lying_detection():
    points = [(50.0, 40.0, 0.9) for _ in range(17)]
    for index, x in ((5, 20.0), (6, 25.0), (11, 70.0), (12, 75.0)):
        points[index] = (x, 40.0, 0.9)
    return Detection(
        bbox=(0.0, 0.0, 180.0, 80.0),
        confidence=0.9,
        keypoints=tuple(Keypoint(*point) for point in points),
    )


class ShadowRuleEngineTest(unittest.TestCase):
    def test_static_lying_is_reported_without_emitting_a_fall_event(self):
        engine = ShadowRuleEngine()

        update = engine.update([lying_detection()], event_ns=1, session_id="a")

        self.assertEqual(update.raw_posture.posture, Posture.LYING)
        self.assertEqual(update.stabilized_posture.posture, Posture.UNKNOWN)
        self.assertEqual(update.fall.status, FallStatus.NORMAL)
        self.assertIsNone(update.fall.event)

    def test_missing_detection_breaks_temporal_continuity(self):
        engine = ShadowRuleEngine()
        person = lying_detection()
        engine.update([person], event_ns=1, session_id="a")

        missing = engine.update([], event_ns=2, session_id="a")
        reacquired = engine.update([person], event_ns=3, session_id="a")

        self.assertIsNone(missing.raw_posture)
        self.assertEqual(missing.stabilized_posture.posture, Posture.UNKNOWN)
        self.assertEqual(missing.tracking.reason, "sin_deteccion")
        self.assertFalse(reacquired.tracking.continuous)

    def test_multiple_detections_reset_shadow_history(self):
        engine = ShadowRuleEngine()
        person = lying_detection()
        engine.update([person], event_ns=1, session_id="a")

        update = engine.update([person, person], event_ns=2, session_id="a")

        self.assertIsNone(update.raw_posture)
        self.assertEqual(update.tracking.reason, "multiples_detecciones")
        self.assertEqual(update.fall.status, FallStatus.NORMAL)

    def test_explicit_interrupt_clears_state_after_source_failure(self):
        engine = ShadowRuleEngine()
        engine.update([lying_detection()], event_ns=1, session_id="a")

        interrupted = engine.interrupt("lectura_fallida")

        self.assertEqual(interrupted.stabilized_posture.posture, Posture.UNKNOWN)
        self.assertEqual(interrupted.stabilized_posture.reason, "lectura_fallida")
        self.assertEqual(interrupted.fall.status, FallStatus.NORMAL)


if __name__ == "__main__":
    unittest.main()
