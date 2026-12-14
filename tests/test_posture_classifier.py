import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.configuracion import PostureRuleSettings
from fallmonitor.reglas.clasificador_postura import Posture, classify_posture


def pose_detection(
    left_points,
    *,
    right_points=None,
    bbox=(0.0, 0.0, 100.0, 180.0),
):
    points = [(50.0, 10.0, 0.9) for _ in range(17)]
    for indices, side_points in (
        ((5, 11, 13, 15), left_points),
        ((6, 12, 14, 16), right_points or left_points),
    ):
        for index, (x, y) in zip(indices, side_points):
            points[index] = (x, y, 0.9)
    return Detection(
        bbox=bbox,
        confidence=0.9,
        keypoints=tuple(Keypoint(*point) for point in points),
    )


BENT_POINTS = ((140, 55), (60, 80), (55, 130), (55, 175))

STANDING_POINTS = ((50, 20), (50, 70), (50, 120), (50, 170))
SITTING_POINTS = ((50, 20), (50, 80), (90, 85), (90, 140))
LYING_POINTS = ((20, 50), (70, 50), (110, 50), (150, 50))


class StaticPostureClassifierTest(unittest.TestCase):
    def test_classifies_clear_standing_pose(self):
        detection = pose_detection(STANDING_POINTS)

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.STANDING)

    def test_posture_thresholds_can_be_configured_without_model_specific_settings(self):
        leaning_pose = pose_detection(
            ((60, 20), (50, 70), (50, 120), (50, 170))
        )

        result = classify_posture(
            leaning_pose,
            settings=PostureRuleSettings(standing_trunk_max_deg=5.0),
        )

        self.assertEqual(result.posture, Posture.UNKNOWN)

    def test_classifies_clear_sitting_pose(self):
        detection = pose_detection(SITTING_POINTS)

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.SITTING)

    def test_classifies_horizontal_pose_as_lying_not_floor_state(self):
        detection = pose_detection(
            LYING_POINTS,
            bbox=(0.0, 0.0, 180.0, 80.0),
        )

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.LYING)
        self.assertNotEqual(result.posture.value, "FLOOR")

    def test_uses_one_complete_side_when_the_other_is_occluded(self):
        detection = pose_detection(STANDING_POINTS)
        points = list(detection.keypoints)
        for index in (6, 12, 14, 16):
            point = points[index]
            points[index] = Keypoint(point.x, point.y, 0.1)
        detection = Detection(
            bbox=detection.bbox,
            confidence=detection.confidence,
            keypoints=tuple(points),
        )

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.STANDING)

    def test_returns_unknown_when_reliable_sides_conflict(self):
        detection = pose_detection(
            STANDING_POINTS,
            right_points=SITTING_POINTS,
        )

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.UNKNOWN)
        self.assertIsNotNone(result.reason)

    def test_sitting_wins_side_conflict_cuando_se_activa(self):
        # Sentado asimétrico (ADL_04): un lado sentado completo y el otro
        # de pie por pierna extendida. Con el opt-in resuelve SITTING.
        detection = pose_detection(
            STANDING_POINTS,
            right_points=SITTING_POINTS,
        )

        result = classify_posture(
            detection,
            settings=PostureRuleSettings(sitting_wins_side_conflict=True),
        )

        self.assertEqual(result.posture, Posture.SITTING)
        self.assertIsNone(result.reason)

    def test_sitting_wins_no_gana_a_lying(self):
        detection = pose_detection(
            LYING_POINTS,
            right_points=SITTING_POINTS,
            bbox=(0.0, 0.0, 180.0, 80.0),
        )

        result = classify_posture(
            detection,
            settings=PostureRuleSettings(sitting_wins_side_conflict=True),
        )

        self.assertEqual(result.posture, Posture.UNKNOWN)
        self.assertEqual(result.reason, "lados_en_conflicto")

    def test_flexionado_sin_optin_sigue_siendo_lying(self):
        # Control por defecto: el flexionado pasa el gate LYING (comportamiento
        # actual C2); la abstención solo actúa con el flag activo.
        detection = pose_detection(BENT_POINTS, bbox=(0.0, 0.0, 200.0, 190.0))

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.LYING)

    def test_flexionado_con_optin_se_abstiene(self):
        detection = pose_detection(BENT_POINTS, bbox=(0.0, 0.0, 200.0, 190.0))

        result = classify_posture(
            detection,
            settings=PostureRuleSettings(bent_over_abstains_lying=True),
        )

        self.assertEqual(result.posture, Posture.UNKNOWN)
        self.assertEqual(result.reason, "evidencia_ambigua")

    def test_tumbado_real_no_se_abstiene_con_optin_flexion(self):
        detection = pose_detection(
            LYING_POINTS,
            bbox=(0.0, 0.0, 180.0, 80.0),
        )

        result = classify_posture(
            detection,
            settings=PostureRuleSettings(bent_over_abstains_lying=True),
        )

        self.assertEqual(result.posture, Posture.LYING)

    def test_sitting_wins_side_conflict_debe_ser_bool(self):
        with self.assertRaises(ValueError):
            PostureRuleSettings(sitting_wins_side_conflict="si")

    def test_uses_classifiable_side_when_other_complete_side_is_ambiguous(self):
        detection = pose_detection(
            STANDING_POINTS,
            right_points=((50, 20), (50, 70), (80, 100), (80, 140)),
        )

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.STANDING)

    def test_returns_unknown_for_front_facing_ambiguous_pose(self):
        front_facing = ((20, 30), (20, 30), (20, 30), (20, 30))
        detection = pose_detection(front_facing)

        result = classify_posture(detection)

        self.assertEqual(result.posture, Posture.UNKNOWN)


if __name__ == "__main__":
    unittest.main()
