"""S27/F5: experimental continuous-score LYING and side-conflict flags.

All variants live behind PostureRuleSettings flags that default to off.
With flags off, classify_posture must behave exactly as before this work.
Thresholds in these unit tests mirror the C2 visor values (trunk 25 deg,
bbox aspect 0.8) because classify_posture defaults differ (65 deg / 1.0).
"""

import math
import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.clasificador_postura import Posture, classify_posture
from fallmonitor.reglas.configuracion import PostureRuleSettings

# COCO-17 indices used by rasgos_pose per side chain.
_LEFT = (5, 11, 13, 15)   # shoulder, hip, knee, ankle
_RIGHT = (6, 12, 14, 16)


def _straight_chain(x, trunk_deg):
    """Shoulder->ankle collinear chain rotated trunk_deg from vertical."""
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
        # Trunk 22 deg (< 25) with passing aspect: straight chain reads STANDING.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 1.2)
        result = classify_posture(det, settings=_settings())
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_compensa_deficit_de_tronco(self):
        # n_trunk=-0.12, n_aspect=+1.5 -> mean well above tau=0, floor ok.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 2.0)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIs(result.posture, Posture.LYING)

    def test_score_suelo_bloquea_deficit_excesivo(self):
        # n_trunk=-0.60 < floor -0.25 even with huge aspect surplus.
        det = _detection(_straight_chain(50, 10), _straight_chain(120, 10), 2.0)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_tau_bloquea_media_negativa(self):
        # n_trunk=-0.12, n_aspect=+0.0625 -> mean < 0.
        det = _detection(_straight_chain(50, 22), _straight_chain(120, 22), 0.85)
        result = classify_posture(
            det, settings=_settings(lying_score_enabled=True)
        )
        self.assertIsNot(result.posture, Posture.LYING)

    def test_score_compensa_deficit_de_aspecto(self):
        # A2 pattern: trunk 80 deg (n=+2.2), aspect 0.65 (n=-0.1875 >= -0.25).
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
        # Lying side trunk 30 deg -> normalized margin (30-25)/25 = 0.2 < 0.5.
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
        # Battery: explicit flags-off settings must match plain thresholds.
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
