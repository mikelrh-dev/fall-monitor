"""Flags experimentales de puntuación continua de LYING y de conflicto entre lados.

Todas las variantes viven tras flags de PostureRuleSettings desactivados por defecto.
Con las flags desactivadas, classify_posture debe comportarse exactamente como antes de este trabajo.
Los umbrales en estos tests unitarios reflejan los valores usados en el visor (tronco 25 deg,
aspecto de bbox 0.8) porque los valores por defecto de classify_posture difieren (65 deg / 1.0).
"""

import math
import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.clasificador_postura import Posture, classify_posture
from fallmonitor.reglas.configuracion import PostureRuleSettings

# Índices COCO-17 usados por rasgos_pose en cada cadena lateral.
_LEFT = (5, 11, 13, 15)   # hombro, cadera, rodilla, tobillo
_RIGHT = (6, 12, 14, 16)


def _straight_chain(x, trunk_deg):
    """Cadena colineal hombro->tobillo girada trunk_deg desde la vertical."""
    theta = math.radians(trunk_deg)
    dx, dy = math.sin(theta) * 40.0, math.cos(theta) * 40.0
    shoulder = (x, 100.0)
    hip = (shoulder[0] + dx, shoulder[1] + dy)
    knee = (hip[0] + dx, hip[1] + dy)
    ankle = (knee[0] + dx, knee[1] + dy)
    return shoulder, hip, knee, ankle


def _sitting_chain(x):
    shoulder = (x, 100.0)
    hip = (x + 8.0, 140.0)
    knee = (hip[0] + 32.0, hip[1] + 4.0)
    ankle = (knee[0] + 4.0, knee[1] + 30.0)
    return shoulder, hip, knee, ankle


def _detection(left_chain, right_chain, aspect):
    points = [(0.0, 0.0)] * 17
    for index, point in zip(_LEFT, left_chain):
        points[index] = point
    for index, point in zip(_RIGHT, right_chain):
        points[index] = point
    height = 100.0
    return Detection(
        bbox=(0.0, 0.0, aspect * height, height),
        confidence=0.9,
        keypoints=tuple(Keypoint(x, y, 0.9) for x, y in points),
    )


def _settings(**overrides):
    base = {
        "keypoint_confidence_threshold": 0.5,
        "lying_trunk_min_deg": 25.0,
        "lying_bbox_aspect_min": 0.8,
    }
    base.update(overrides)
    return PostureRuleSettings(**base)


class TestGeometriaContinuaS27(unittest.TestCase):
    def test_flags_desactivados_por_defecto(self):
        settings = PostureRuleSettings()
        self.assertFalse(settings.lying_score_enabled)
        self.assertFalse(settings.lying_wins_side_conflict)

    def test_sin_flag_el_casi_lying_no_es_lying(self):
        # Tronco a 22 deg (< 25) con aspecto suficiente: la cadena recta se lee STANDING.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 1.2)
        result = classify_posture(det, settings=_settings())
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_compensa_deficit_de_tronco(self):
        # n_trunk=-0.12, n_aspect=+1.5 -> media muy por encima de tau=0, suelo correcto.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 2.0)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIs(result.posture, Posture.LYING)

    def test_score_suelo_bloquea_deficit_excesivo(self):
        # n_trunk=-0.60 < suelo -0.25 incluso con un excedente de aspecto enorme.
        det = _detection(_straight_chain(50, 10), _straight_chain(120, 10), 2.0)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_tau_bloquea_media_negativa(self):
        # n_trunk=-0.12, n_aspect=+0.0625 -> media < 0.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 0.85)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_compensa_deficit_de_aspecto(self):
        # Patrón: tronco a 80 deg (n=+2.2), aspecto 0.65 (n=-0.1875 >= -0.25).
        det = _detection(_straight_chain(50, 80), _straight_chain(120, 80), 0.65)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIs(result.posture, Posture.LYING)

    def test_conflicto_abstiene_sin_flag(self):
        det = _detection(_straight_chain(50, 70), _straight_chain(120, 10), 1.6)
        result = classify_posture(det, settings=_settings())
        self.assertIs(result.posture, Posture.UNKNOWN)
        self.assertEqual(result.reason, "lados_en_conflicto")

    def test_conflicto_gana_lying_con_flag(self):
        det = _detection(_straight_chain(50, 70), _straight_chain(120, 10), 1.6)
        result = classify_posture(
            det, settings=_settings(lying_wins_side_conflict=True)
        )
        self.assertIs(result.posture, Posture.LYING)

    def test_conflicto_margen_exigente_abstiene(self):
        # Lado LYING con tronco a 30 deg -> margen normalizado (30-25)/25 = 0.2 < 0.5.
        det = _detection(_straight_chain(50, 30), _straight_chain(120, 10), 1.6)
        result = classify_posture(
            det,
            settings=_settings(
                lying_wins_side_conflict=True,
                lying_conflict_min_trunk_margin=0.5,
            ),
        )
        self.assertIs(result.posture, Posture.UNKNOWN)

    def test_conflicto_standing_sitting_no_cambia(self):
        det = _detection(_straight_chain(50, 10), _sitting_chain(120), 0.4)
        result = classify_posture(
            det, settings=_settings(lying_wins_side_conflict=True)
        )
        self.assertIs(result.posture, Posture.UNKNOWN)
        self.assertEqual(result.reason, "lados_en_conflicto")

    def test_flags_off_equivalen_a_la_conjuncion_previa(self):
        # Batería: los ajustes con las flags explícitamente desactivadas deben coincidir con los umbrales simples.
        for trunk in (5.0, 22.0, 25.0, 40.0, 70.0):
            for aspect in (0.3, 0.8, 1.2):
                det = _detection(
                    _straight_chain(50, trunk), _straight_chain(120, trunk), aspect
                )
                plain = classify_posture(det, settings=_settings())
                explicit_off = classify_posture(
                    det,
                    settings=_settings(
                        lying_score_enabled=False,
                        lying_score_tau=0.0,
                        lying_score_floor=-0.25,
                        lying_wins_side_conflict=False,
                        lying_conflict_min_trunk_margin=0.0,
                    ),
                )
                self.assertEqual(
                    (plain.posture, plain.reason),
                    (explicit_off.posture, explicit_off.reason),
                    f"trunk={trunk} aspect={aspect}",
                )


if __name__ == "__main__":
    unittest.main()
