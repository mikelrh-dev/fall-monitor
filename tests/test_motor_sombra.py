import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import (
    FallRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
)
from fallmonitor.reglas.evento_caida import (
    FallDetector,
    FallEvent,
    FallStatus,
    FallUpdate,
    MotionSample,
)
from fallmonitor.reglas.motor_sombra import ShadowRuleEngine


def lying_detection():
    points = [(50.0, 40.0, 0.9) for _ in range(17)]
    for index, x in ((5, 20.0), (6, 25.0), (11, 70.0), (12, 75.0)):
        points[index] = (x, 40.0, 0.9)
    return Detection(
        bbox=(0.0, 0.0, 180.0, 80.0),
        confidence=0.9,
        keypoints=tuple(Keypoint(*point) for point in points),
    )


def low_quality_edge_detection():
    points = tuple(Keypoint(10.0, 40.0, 0.1) for _ in range(17))
    return Detection(
        bbox=(0.0, 0.0, 38.0, 90.0),
        confidence=0.3,
        keypoints=points,
    )


class ShadowRuleEngineTest(unittest.TestCase):
    @staticmethod
    def _seeded_candidate_detector(tolerance_ns=0):
        detector = FallDetector(pose_gap_tolerance_ns=tolerance_ns)
        detector.update(
            MotionSample(
                event_ns=1_000_000_000,
                session_id="a",
                posture=Posture.STANDING,
                hip_y=120.0,
                shoulder_y=40.0,
                trunk_angle_deg=5.0,
                person_height_px=200.0,
                torso_length_px=80.0,
            )
        )
        detector.update(
            MotionSample(
                event_ns=1_300_000_000,
                session_id="a",
                posture=Posture.LYING,
                hip_y=160.0,
                shoulder_y=150.0,
                trunk_angle_deg=85.0,
                person_height_px=80.0,
                torso_length_px=130.0,
            )
        )
        assert detector.has_active_candidate
        return detector

    def test_missing_detection_preserves_candidate_when_gap_tolerance_enabled(self):
        detector = self._seeded_candidate_detector(tolerance_ns=300_000_000)
        settings = ShadowRuleSettings(
            fall=FallRuleSettings(pose_gap_tolerance_ns=300_000_000)
        )
        engine = ShadowRuleEngine(settings=settings, fall_detector=detector)

        missing = engine.update([], event_ns=1_425_000_000, session_id="a")

        self.assertEqual(missing.tracking.reason, "sin_deteccion")
        self.assertEqual(missing.fall.status, FallStatus.CANDIDATE)

    def test_missing_detection_resets_candidate_by_default(self):
        detector = self._seeded_candidate_detector(tolerance_ns=0)
        engine = ShadowRuleEngine(fall_detector=detector)

        missing = engine.update([], event_ns=1_425_000_000, session_id="a")

        self.assertEqual(missing.tracking.reason, "sin_deteccion")
        self.assertEqual(missing.fall.status, FallStatus.NORMAL)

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

    def test_rule_settings_keep_pose_and_stabilizer_continuous_at_configured_cadence(self):
        settings = ShadowRuleSettings(
            tracking=TrackingRuleSettings(max_gap_ns=500_000_000),
            stabilization=StabilizationRuleSettings(max_gap_ns=500_000_000),
        )
        engine = ShadowRuleEngine(settings=settings)
        person = lying_detection()
        weak_edge = low_quality_edge_detection()

        engine.update([weak_edge, person], event_ns=0, session_id="clip")
        update = engine.update(
            [person, weak_edge],
            event_ns=500_000_000,
            session_id="clip",
        )

        self.assertIs(update.tracking.detection, person)
        self.assertTrue(update.tracking.continuous)
        self.assertEqual(update.raw_posture.posture, Posture.LYING)
        self.assertEqual(update.stabilized_posture.posture, Posture.LYING)

    def test_explicit_interrupt_clears_state_after_source_failure(self):
        engine = ShadowRuleEngine()
        engine.update([lying_detection()], event_ns=1, session_id="a")

        interrupted = engine.interrupt("lectura_fallida")

        self.assertEqual(interrupted.stabilized_posture.posture, Posture.UNKNOWN)
        self.assertEqual(interrupted.stabilized_posture.reason, "lectura_fallida")
        self.assertEqual(interrupted.fall.status, FallStatus.NORMAL)

    def test_multi_track_returns_independent_person_outputs_and_suppresses_young_tracks(self):
        engine = ShadowRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    multi_track_enabled=True,
                    multi_track_min_hits=2,
                )
            )
        )
        second_person = Detection(
            bbox=(300.0, 0.0, 480.0, 80.0),
            confidence=0.9,
            keypoints=tuple(
                Keypoint(point.x + 300.0, point.y, point.confidence)
                for point in lying_detection().keypoints
            ),
        )
        first = engine.update(
            [lying_detection(), second_person],
            event_ns=1,
            session_id="clip",
        )
        second = engine.update(
            [second_person, lying_detection()],
            event_ns=2,
            session_id="clip",
        )

        self.assertEqual(len(first.tracks), 2)
        self.assertEqual(len(second.tracks), 2)
        self.assertEqual(first.tracks[0].fall.reason, "track_joven")
        self.assertTrue(all(track.hits == 2 for track in second.tracks))
        self.assertEqual(
            {track.track_id for track in first.tracks},
            {track.track_id for track in second.tracks},
        )

    def _dedup_engine(self):
        return ShadowRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    fall_dedup_window_ns=15_000_000_000,
                    fall_dedup_max_center_dist_rel=0.75,
                )
            )
        )

    def test_dedup_suprime_mismo_sitio_pronto_pero_no_lejos_ni_tarde(self):
        engine = self._dedup_engine()
        evento = FallEvent(
            event_ns=1_000_000_000, onset_estimate_ns=0, session_id="clip"
        )
        caja = (0.0, 0.0, 100.0, 100.0)
        caja_lejos = (400.0, 0.0, 500.0, 100.0)

        def emitir(bbox, ns, sesion="clip"):
            return engine._apply_event_dedup(
                FallUpdate(FallStatus.CONFIRMED, evento, None),
                bbox=bbox,
                event_ns=ns,
                session_id=sesion,
            )

        self.assertIsNotNone(emitir(caja, 1_000_000_000).event)
        # Mismo sitio y dentro de ventana: duplicado suprimido.
        duplicado = emitir((10.0, 5.0, 110.0, 105.0), 3_000_000_000)
        self.assertIsNone(duplicado.event)
        self.assertEqual(duplicado.reason, "episodio_duplicado_suprimido")
        self.assertEqual(duplicado.status, FallStatus.CONFIRMED)
        # Lejos (otra persona): la segunda caída sí emite.
        self.assertIsNotNone(emitir(caja_lejos, 4_000_000_000).event)
        # Mismo sitio pero tras la ventana: segunda caída real emite.
        self.assertIsNotNone(emitir(caja, 30_000_000_000).event)
        # Otra sesión: sin memoria del episodio anterior.
        self.assertIsNotNone(emitir(caja, 31_000_000_000, sesion="otra").event)

    def test_gate_estabilizada_retiene_y_emite_al_llegar_lying(self):
        engine = ShadowRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    fall_confirm_require_stabilized_lying=True,
                    fall_confirm_stabilized_timeout_ns=1_000_000_000,
                )
            )
        )
        evento = FallEvent(
            event_ns=1_000_000_000, onset_estimate_ns=0, session_id="clip"
        )
        confirmado = FallUpdate(FallStatus.CONFIRMED, evento, None)
        en_espera, pending = engine._gate_stabilized_confirmation(
            confirmado,
            None,
            stabilized_posture=Posture.STANDING,
            event_ns=1_000_000_000,
            session_id="clip",
        )
        self.assertIsNone(en_espera.event)
        self.assertEqual(en_espera.reason, "confirmacion_en_espera_estabilizada")
        self.assertIsNotNone(pending)

        emitido, pending = engine._gate_stabilized_confirmation(
            FallUpdate(FallStatus.CONFIRMED, None, "recuperacion_no_observada"),
            pending,
            stabilized_posture=Posture.LYING,
            event_ns=1_300_000_000,
            session_id="clip",
        )
        self.assertIs(emitido.event, evento)
        self.assertIsNone(pending)

    def test_gate_estabilizada_descarta_si_no_llega_lying_en_plazo(self):
        engine = ShadowRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    fall_confirm_require_stabilized_lying=True,
                    fall_confirm_stabilized_timeout_ns=500_000_000,
                )
            )
        )
        evento = FallEvent(
            event_ns=1_000_000_000, onset_estimate_ns=0, session_id="clip"
        )
        _, pending = engine._gate_stabilized_confirmation(
            FallUpdate(FallStatus.CONFIRMED, evento, None),
            None,
            stabilized_posture=Posture.STANDING,
            event_ns=1_000_000_000,
            session_id="clip",
        )
        self.assertIsNotNone(pending)
        sin_evento, pending = engine._gate_stabilized_confirmation(
            FallUpdate(FallStatus.CONFIRMED, None, "recuperacion_no_observada"),
            pending,
            stabilized_posture=Posture.STANDING,
            event_ns=2_000_000_000,
            session_id="clip",
        )
        self.assertIsNone(sin_evento.event)
        self.assertIsNone(pending)

    def test_gate_apagado_deja_pasar_el_evento(self):
        engine = ShadowRuleEngine()
        evento = FallEvent(
            event_ns=1_000_000_000, onset_estimate_ns=0, session_id="clip"
        )
        salida, pending = engine._gate_stabilized_confirmation(
            FallUpdate(FallStatus.CONFIRMED, evento, None),
            None,
            stabilized_posture=Posture.STANDING,
            event_ns=1_000_000_000,
            session_id="clip",
        )
        self.assertIs(salida.event, evento)
        self.assertIsNone(pending)

    def test_motion_sample_override_estabilizada_y_default_cruda(self):
        from fallmonitor.reglas.clasificador_postura import classify_posture

        engine = ShadowRuleEngine()
        deteccion = lying_detection()
        resultado = classify_posture(deteccion)
        self.assertEqual(resultado.posture, Posture.LYING)

        cruda = engine._motion_sample(
            deteccion, resultado, event_ns=0, session_id="clip"
        )
        self.assertIsNotNone(cruda)
        self.assertEqual(cruda.posture, Posture.LYING)

        estabilizada = engine._motion_sample(
            deteccion,
            resultado,
            event_ns=0,
            session_id="clip",
            posture_override=Posture.STANDING,
        )
        self.assertIsNotNone(estabilizada)
        self.assertEqual(estabilizada.posture, Posture.STANDING)

    def test_detector_stabilized_setting_invalido_falla(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(detector_use_stabilized_posture="si")

    def test_herencia_episodica_adopta_cerca_y_rechaza_lejos_o_tarde(self):
        from fallmonitor.reglas.motor_sombra import _TrackContext
        from fallmonitor.reglas.seguimiento_postura import PostureStabilizer

        engine = ShadowRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    episode_inheritance_enabled=True,
                    episode_inheritance_window_ns=15_000_000_000,
                    fall_dedup_max_center_dist_rel=0.75,
                )
            )
        )

        def contexto(bbox):
            ctx = _TrackContext(
                stabilizer=PostureStabilizer(), detector=FallDetector()
            )
            ctx.last_bbox = bbox
            return ctx

        caja = (0.0, 0.0, 100.0, 100.0)
        engine._graveyard[7] = (1_000_000_000, contexto(caja))
        # Cerca y dentro de ventana: hereda el contexto (mismo episodio).
        heredado = engine._inherit_context(
            (10.0, 5.0, 110.0, 105.0), event_ns=3_000_000_000
        )
        self.assertIsNotNone(heredado)
        self.assertEqual(engine._graveyard, {})

        engine._graveyard[8] = (1_000_000_000, contexto(caja))
        # Lejos (otra persona): no hereda ni consume la entrada.
        self.assertIsNone(
            engine._inherit_context(
                (400.0, 0.0, 500.0, 100.0), event_ns=3_000_000_000
            )
        )
        self.assertIn(8, engine._graveyard)
        # Tarde (fuera de ventana): no hereda y la entrada se purga.
        self.assertIsNone(
            engine._inherit_context(caja, event_ns=30_000_000_000)
        )
        self.assertEqual(engine._graveyard, {})

    def test_herencia_settings_invalidos_fallan(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(episode_inheritance_enabled="si")
        with self.assertRaises(ValueError):
            TrackingRuleSettings(episode_inheritance_window_ns=-1)

    def test_dedup_settings_invalidos_fallan(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(fall_dedup_window_ns=-1)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(fall_dedup_window_ns=True)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(fall_dedup_max_center_dist_rel=6.0)


if __name__ == "__main__":
    unittest.main()
