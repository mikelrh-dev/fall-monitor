"""Sondas de verificación independiente S55: límites y semántica conservadora."""

import unittest
from unittest import mock

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.agrupacion_duplicadas import agrupar_duplicadas, es_duplicada
from fallmonitor.reglas.configuracion import (
    TrackingRuleSettings,
    shadow_rule_settings_from_mapping,
)
import fallmonitor.reglas.motor_sombra as motor_sombra


def _det(caja, conf, dx=0.0, dy=0.0, visibles=17, kconf=0.9):
    puntos = tuple(
        Keypoint(
            float(100 + (40 * i) % 300 + dx),
            float(100 + (55 * i) % 280 + dy),
            kconf if i < visibles else 0.05,
        )
        for i in range(17)
    )
    return Detection(
        bbox=tuple(float(v) for v in caja), confidence=conf, keypoints=puntos
    )


CAJA = (0.0, 0.0, 400.0, 600.0)


class LimitesSettingsTest(unittest.TestCase):
    def test_rechaza_no_finitos_y_tipos(self):
        for kw in (
            {"duplicate_grouping_iou_min": float("nan")},
            {"duplicate_grouping_max_kp_dist": float("inf")},
            {"duplicate_grouping_min_common": 18},
            {"duplicate_grouping_min_common": True},
            {"duplicate_grouping_enabled": 1},
        ):
            with self.assertRaises(ValueError):
                TrackingRuleSettings(**kw)

    def test_acepta_limites(self):
        TrackingRuleSettings(
            duplicate_grouping_iou_min=0.0,
            duplicate_grouping_max_kp_dist=1.0,
            duplicate_grouping_min_common=1,
            duplicate_grouping_enabled=True,
        )


class SemanticaConservadoraTest(unittest.TestCase):
    def test_umbrales_inclusivos_y_evidencia_conjunta(self):
        a = _det(CAJA, 0.9)
        b = _det((60.0, 40.0, 460.0, 640.0), 0.7, dx=6.0, dy=4.0)
        self.assertTrue(
            es_duplicada(a, b, iou_min=0.65, dist_max=0.010, min_common=8)
        )
        self.assertFalse(
            es_duplicada(a, b, iou_min=0.66, dist_max=0.010, min_common=8)
        )
        self.assertFalse(
            es_duplicada(a, b, iou_min=0.65, dist_max=0.009, min_common=8)
        )

    def test_min_common_exacto_y_confianza_kp(self):
        a = _det(CAJA, 0.9)
        b = _det((60.0, 40.0, 460.0, 640.0), 0.7, dx=6.0, dy=4.0)
        ocho = _det((60.0, 40.0, 460.0, 640.0), 0.7, dx=6.0, dy=4.0, visibles=8)
        siete = _det((60.0, 40.0, 460.0, 640.0), 0.7, dx=6.0, dy=4.0, visibles=7)
        self.assertTrue(
            es_duplicada(a, ocho, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertFalse(
            es_duplicada(a, siete, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertTrue(
            es_duplicada(a, b, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertTrue(
            es_duplicada(
                a,
                _det((60.0, 40.0, 460.0, 640.0), 0.7, 6.0, 4.0, kconf=0.15),
                iou_min=0.3,
                dist_max=0.15,
                min_common=8,
            )
        )
        self.assertFalse(
            es_duplicada(
                a,
                _det((60.0, 40.0, 460.0, 640.0), 0.7, 6.0, 4.0, kconf=0.149),
                iou_min=0.3,
                dist_max=0.15,
                min_common=8,
            )
        )

    def test_greedy_no_transitiva_conserva_de_mas(self):
        a = _det(CAJA, 0.9)
        b = _det((60.0, 40.0, 460.0, 640.0), 0.8, dx=110.0)
        c = _det((120.0, 80.0, 520.0, 680.0), 0.7, dx=220.0)
        self.assertTrue(
            es_duplicada(a, b, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertTrue(
            es_duplicada(b, c, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertFalse(
            es_duplicada(a, c, iou_min=0.3, dist_max=0.15, min_common=8)
        )
        self.assertEqual(
            [
                d.confidence
                for d in agrupar_duplicadas(
                    (c, a, b), iou_min=0.3, dist_max=0.15, min_common=8
                )
            ],
            [0.9, 0.7],
        )

    def test_motor_no_agrupa_con_flag_off(self):
        settings = shadow_rule_settings_from_mapping(
            {"tracking": {"multi_track_enabled": True, "multi_track_min_hits": 2}}
        )
        motor = motor_sombra.ShadowRuleEngine(settings=settings)
        with mock.patch.object(
            motor_sombra, "agrupar_duplicadas", wraps=motor_sombra.agrupar_duplicadas
        ) as espia:
            motor.update(
                (
                    _det(CAJA, 0.9),
                    _det((60.0, 40.0, 460.0, 640.0), 0.7, 6.0, 4.0),
                ),
                event_ns=0,
                session_id="probe",
            )
        espia.assert_not_called()


if __name__ == "__main__":
    unittest.main()
