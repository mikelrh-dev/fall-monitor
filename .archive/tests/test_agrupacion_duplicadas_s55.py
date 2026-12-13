"""S55: agrupación conservadora de detecciones duplicadas (opt-in, off por defecto)."""

from __future__ import annotations

import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.agrupacion_duplicadas import agrupar_duplicadas
from fallmonitor.reglas.configuracion import (
    TrackingRuleSettings,
    shadow_rule_settings_from_mapping,
)
from fallmonitor.reglas.motor_sombra import ShadowRuleEngine


def _deteccion(caja, confianza, desplazamiento=(0.0, 0.0), visibles=17):
    puntos = tuple(
        Keypoint(
            float(100 + (40 * i) % 300 + desplazamiento[0]),
            float(100 + (55 * i) % 280 + desplazamiento[1]),
            0.9 if i < visibles else 0.05,
        )
        for i in range(17)
    )
    return Detection(
        bbox=tuple(float(v) for v in caja), confidence=confianza, keypoints=puntos
    )


CAJA = (0.0, 0.0, 400.0, 600.0)


class AgruparDuplicadasTest(unittest.TestCase):
    def test_agrupa_mismo_cuerpo_conservando_mayor_confianza(self):
        principal = _deteccion(CAJA, 0.9)
        duplicada = _deteccion(
            (60.0, 40.0, 460.0, 640.0), 0.7, desplazamiento=(6.0, 4.0)
        )
        salida = agrupar_duplicadas(
            (duplicada, principal), iou_min=0.30, dist_max=0.15, min_common=8
        )
        self.assertEqual(salida, (principal,))

    def test_no_agrupa_persona_distinta_solapada(self):
        principal = _deteccion(CAJA, 0.9)
        otra = _deteccion(
            (180.0, 60.0, 580.0, 660.0), 0.85, desplazamiento=(190.0, 30.0)
        )
        salida = agrupar_duplicadas(
            (principal, otra), iou_min=0.30, dist_max=0.15, min_common=8
        )
        self.assertEqual(len(salida), 2)

    def test_abstiene_sin_keypoints_comunes_suficientes(self):
        principal = _deteccion(CAJA, 0.9)
        escasa = _deteccion(CAJA, 0.8, visibles=5)
        salida = agrupar_duplicadas(
            (principal, escasa), iou_min=0.30, dist_max=0.15, min_common=8
        )
        self.assertEqual(len(salida), 2)

    def test_una_sola_deteccion_pasa_intacta(self):
        principal = _deteccion(CAJA, 0.9)
        salida = agrupar_duplicadas(
            (principal,), iou_min=0.30, dist_max=0.15, min_common=8
        )
        self.assertEqual(salida, (principal,))


class SettingsAgrupacionTest(unittest.TestCase):
    def test_valores_por_defecto_apagados(self):
        settings = TrackingRuleSettings()
        self.assertFalse(settings.duplicate_grouping_enabled)
        self.assertEqual(settings.duplicate_grouping_iou_min, 0.30)
        self.assertEqual(settings.duplicate_grouping_max_kp_dist, 0.15)
        self.assertEqual(settings.duplicate_grouping_min_common, 8)

    def test_valida_rangos(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(duplicate_grouping_iou_min=1.5)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(duplicate_grouping_max_kp_dist=-0.1)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(duplicate_grouping_min_common=0)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(duplicate_grouping_enabled=1)


def _motor(agrupar: bool) -> ShadowRuleEngine:
    settings = shadow_rule_settings_from_mapping(
        {
            "tracking": {
                "multi_track_enabled": True,
                "multi_track_min_hits": 2,
                "bootstrap_selection_mode": "dominant",
                "bootstrap_dominance_ratio": 1.05,
                "pose_eligibility_enabled": False,
                "minimum_body_keypoints": 2,
                "duplicate_grouping_enabled": agrupar,
            }
        }
    )
    return ShadowRuleEngine(settings=settings)


class MotorAgrupacionTest(unittest.TestCase):
    def _secuencia(self, motor: ShadowRuleEngine) -> int:
        principal = _deteccion(CAJA, 0.9)
        duplicada = _deteccion(
            (60.0, 40.0, 460.0, 640.0), 0.7, desplazamiento=(6.0, 4.0)
        )
        ultimo = None
        for paso in range(3):
            ultimo = motor.update(
                (principal, duplicada),
                event_ns=paso * 125_000_000,
                session_id="s55-test",
            )
        return len(ultimo.tracks)

    def test_sin_agrupar_crea_dos_tracks_y_agrupando_uno(self):
        self.assertEqual(self._secuencia(_motor(False)), 2)
        self.assertEqual(self._secuencia(_motor(True)), 1)

    def test_dos_personas_no_se_fusionan_en_el_motor(self):
        motor = _motor(True)
        otra = _deteccion(
            (500.0, 0.0, 900.0, 600.0), 0.85, desplazamiento=(520.0, 0.0)
        )
        principal = _deteccion((0.0, 0.0, 400.0, 600.0), 0.9)
        ultimo = None
        for paso in range(3):
            ultimo = motor.update(
                (principal, otra),
                event_ns=paso * 125_000_000,
                session_id="s55-test",
            )
        self.assertEqual(len(ultimo.tracks), 2)


if __name__ == "__main__":
    unittest.main()
