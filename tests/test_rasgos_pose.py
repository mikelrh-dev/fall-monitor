import unittest

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.rasgos_pose import extract_pose_features


def deteccion_con_puntos(overrides=None, bbox=(0.0, 0.0, 100.0, 180.0)):
    puntos = [(50.0, 10.0, 0.9) for _ in range(17)]
    puntos[5] = (35.0, 30.0, 0.9)
    puntos[11] = (35.0, 80.0, 0.9)
    puntos[13] = (35.0, 120.0, 0.9)
    puntos[15] = (35.0, 160.0, 0.9)
    puntos[6] = (65.0, 30.0, 0.9)
    puntos[12] = (65.0, 80.0, 0.9)
    puntos[14] = (65.0, 120.0, 0.9)
    puntos[16] = (65.0, 160.0, 0.9)
    if overrides:
        for indice, punto in overrides.items():
            puntos[indice] = punto
    keypoints = tuple(Keypoint(*punto) for punto in puntos)
    return Detection(bbox=bbox, confidence=0.9, keypoints=keypoints)


class PoseFeatureExtractionTest(unittest.TestCase):
    def test_extracts_features_for_each_side_without_cross_side_fallback(self):
        detection = deteccion_con_puntos({13: (35.0, 120.0, 0.1)})

        features = extract_pose_features(detection, confidence_threshold=0.5)

        self.assertIsNone(features.left.knee_angle_deg)
        self.assertIsNotNone(features.right.knee_angle_deg)
        self.assertEqual(features.left.trunk_angle_deg, 0.0)
        self.assertEqual(features.right.trunk_angle_deg, 0.0)

    def test_angles_are_invariant_to_translation_and_uniform_scale(self):
        original_detection = deteccion_con_puntos()
        original = extract_pose_features(original_detection)
        transformed_detection = Detection(
            bbox=(300.0, -40.0, 550.0, 410.0),
            confidence=original_detection.confidence,
            keypoints=tuple(
                Keypoint(point.x * 2.5 + 300.0, point.y * 2.5 - 40.0, point.confidence)
                for point in original_detection.keypoints
            ),
        )
        transformed = extract_pose_features(transformed_detection)

        for side in ("left", "right"):
            self.assertAlmostEqual(
                getattr(original, side).trunk_angle_deg,
                getattr(transformed, side).trunk_angle_deg,
            )
            self.assertAlmostEqual(
                getattr(original, side).knee_angle_deg,
                getattr(transformed, side).knee_angle_deg,
            )

    def test_degenerate_joint_and_low_confidence_points_are_unknown(self):
        detection = deteccion_con_puntos(
            {
                5: (20.0, 50.0, 0.9),
                11: (20.0, 50.0, 0.9),
                13: (20.0, 80.0, 0.9),
                15: (20.0, 120.0, 0.9),
                6: (80.0, 50.0, 0.9),
                12: (80.0, 50.0, 0.9),
                14: (80.0, 80.0, 0.9),
                16: (80.0, 120.0, 0.1),
            }
        )

        features = extract_pose_features(detection, confidence_threshold=0.5)

        self.assertIsNone(features.left.trunk_angle_deg)
        self.assertIsNone(features.left.hip_angle_deg)
        self.assertIsNone(features.right.trunk_angle_deg)
        self.assertIsNone(features.right.knee_angle_deg)

    def test_rejects_invalid_confidence_threshold(self):
        with self.assertRaises(ValueError):
            extract_pose_features(deteccion_con_puntos(), confidence_threshold=1.1)


if __name__ == "__main__":
    unittest.main()
