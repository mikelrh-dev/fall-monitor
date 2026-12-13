import sys
import json
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

from diagnostico_sombra import serializar_diagnostico
from fallmonitor.reglas.clasificador_postura import Posture, PostureResult
from fallmonitor.reglas.configuracion import ShadowRuleSettings, TrackingRuleSettings
from fallmonitor.reglas.tipos_evento import FallStatus, FallUpdate, ShadowRuleUpdate
from fallmonitor.reglas.motor_simple import SimpleRuleEngine
from fallmonitor.reglas.seguimiento_postura import (
    StabilizedPosture,
    TrackingResult,
)


class DiagnosticoSombraTest(unittest.TestCase):
    def test_expone_diagnostico_independiente_por_persona(self):
        engine = SimpleRuleEngine(
            settings=ShadowRuleSettings(
                tracking=TrackingRuleSettings(
                    multi_track_enabled=True, multi_track_min_hits=1
                )
            )
        )
        first = crear_deteccion()
        second = crear_deteccion(300.0)
        update = engine.update((first, second), event_ns=1, session_id="clip")

        result = serializar_diagnostico(
            update,
            (first, second),
            confidence_threshold=0.15,
            event_ns=1,
            session_id="clip",
            engine=engine,
        )

        self.assertEqual(len(result["tracks"]), 2)
        self.assertEqual(
            [track["track_id"] for track in result["tracks"]], [1, 2]
        )
        self.assertTrue(all(track["hits"] == 1 for track in result["tracks"]))
        self.assertTrue(all(track["fall_status"] == "NORMAL" for track in result["tracks"]))
        self.assertTrue(all(track["fall_reason"] for track in result["tracks"]))

    def test_expone_motivos_y_geometria_observados_sin_inferir_un_track_id(self):
        detection = crear_deteccion()
        posture = PostureResult(
            Posture.UNKNOWN,
            "evidencia_insuficiente",
            crear_rasgos(),
        )
        update = ShadowRuleUpdate(
            tracking=TrackingResult(detection, False, "hueco_temporal"),
            raw_posture=posture,
            stabilized_posture=StabilizedPosture(
                Posture.UNKNOWN, Posture.UNKNOWN, "pose_no_fiable"
            ),
            fall=FallUpdate(FallStatus.NORMAL, None, "pose_no_fiable"),
        )

        result = serializar_diagnostico(update, (detection,), confidence_threshold=0.5)

        self.assertEqual(result["tracking_reason"], "hueco_temporal")
        self.assertEqual(result["raw_posture"], "UNKNOWN")
        self.assertEqual(result["raw_reason"], "evidencia_insuficiente")
        self.assertEqual(result["stabilized_posture"], "UNKNOWN")
        self.assertEqual(result["fall_status"], "NORMAL")
        self.assertEqual(result["fall_reason"], "pose_no_fiable")
        self.assertEqual(result["event_ns"], 0)
        self.assertEqual(result["detections"][0]["bbox"], [10.0, 20.0, 50.0, 100.0])
        self.assertEqual(result["detections"][0]["keypoints"][0]["confidence"], 0.9)
        self.assertIsNone(result["track_id"])
        self.assertEqual(result["confidence_threshold"], 0.5)
        self.assertEqual(result["motion"]["posture"], "UNKNOWN")
        self.assertNotIn("descent_ratio", result["motion"])

    def test_indica_explicito_cuando_no_hay_deteccion_asociable(self):
        update = ShadowRuleUpdate(
            tracking=TrackingResult(None, False, "multiples_detecciones"),
            raw_posture=None,
            stabilized_posture=StabilizedPosture(
                Posture.UNKNOWN, Posture.UNKNOWN, "multiples_detecciones"
            ),
            fall=FallUpdate(FallStatus.NORMAL, None, "multiples_detecciones"),
        )

        result = serializar_diagnostico(update, (), confidence_threshold=0.5)

        self.assertEqual(result["tracking_reason"], "multiples_detecciones")
        self.assertIsNone(result["raw_posture"])
        self.assertEqual(result["detections"], [])
        self.assertIsNone(result["track_id"])

    def test_expone_la_evidencia_y_umbrales_de_la_instancia_real(self):
        engine = SimpleRuleEngine(confidence_threshold=0.5)
        update = engine.update(
            (crear_deteccion(),),
            event_ns=1_000_000_000,
            session_id="clip",
        )

        result = serializar_diagnostico(
            update,
            (crear_deteccion(),),
            confidence_threshold=0.5,
            event_ns=1_000_000_000,
            session_id="clip",
            engine=engine,
        )

        self.assertEqual(result["motion"]["event_ns"], 1_000_000_000)
        self.assertEqual(result["motion"]["posture"], update.raw_posture.posture.value)
        self.assertIn("fall.min_descent_ratio", result["thresholds"])
        self.assertNotIn("descent_ratio", result["motion"])

    def test_expone_stats_del_filtro_antifantasmas_por_track(self):
        from fallmonitor.reglas.configuracion import load_shadow_rule_settings

        engine = SimpleRuleEngine(
            settings=load_shadow_rule_settings(
                RAIZ_ENTREGA / "configs" / "motor_simple_v1_experimental.json"))
        update = None
        for i in range(3):
            update = engine.update(
                (crear_deteccion(),), event_ns=i * 40_000_000,
                session_id="clip")

        result = serializar_diagnostico(
            update,
            (crear_deteccion(),),
            confidence_threshold=0.5,
            event_ns=2 * 40_000_000,
            session_id="clip",
            engine=engine,
        )

        track = result["tracks"][0]
        self.assertEqual(track["filtro_n"], 3)
        self.assertAlmostEqual(track["filtro_det_mean"], 0.8)
        self.assertAlmostEqual(track["filtro_rango_rel"], 0.0)
        self.assertFalse(track["filtro_suprimido"])

    def test_serializar_no_altera_decisiones_del_motor_y_es_json_estricto(self):
        engine = SimpleRuleEngine(confidence_threshold=0.5)
        control = SimpleRuleEngine(confidence_threshold=0.5)
        detection = crear_deteccion()

        for index in range(10):
            event_ns = index * 40_000_000
            update = engine.update(
                (detection,), event_ns=event_ns, session_id="clip"
            )
            result = serializar_diagnostico(
                update,
                (detection,),
                confidence_threshold=0.5,
                event_ns=event_ns,
                session_id="clip",
                engine=engine,
            )

            json.dumps(result, allow_nan=False)
            reference = control.update(
                (detection,), event_ns=event_ns, session_id="clip"
            )
            self.assertEqual(
                (update.fall, update.stabilized_posture, update.tracking),
                (reference.fall, reference.stabilized_posture, reference.tracking),
            )


def crear_deteccion(x_offset=0.0):
    from fallmonitor.contracts import Detection, Keypoint

    return Detection(
        bbox=(10 + x_offset, 20, 50 + x_offset, 100),
        confidence=0.8,
        keypoints=tuple(
            Keypoint(float(i) + x_offset, float(i + 1), 0.9)
            for i in range(17)
        ),
    )


def crear_rasgos():
    from fallmonitor.reglas.rasgos_pose import PoseFeatures, SidePoseFeatures

    side = SidePoseFeatures(
        shoulder=(20.0, 30.0),
        hip=(25.0, 50.0),
        knee=(25.0, 70.0),
        ankle=(25.0, 90.0),
        trunk_angle_deg=14.0,
        hip_angle_deg=165.0,
        knee_angle_deg=170.0,
        thigh_angle_deg=0.0,
        torso_length_px=20.6,
    )
    return PoseFeatures(side, side, 0.5, 80.0)


if __name__ == "__main__":
    unittest.main()
