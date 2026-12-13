import unittest

from fallmonitor.reglas.configuracion import (
    PostureRuleSettings,
    ShadowRuleSettings,
    TrackingRuleSettings,
    shadow_rule_settings_from_mapping,
)


class ShadowRuleSettingsTest(unittest.TestCase):
    def test_defaults_preserve_production_temporal_and_geometric_thresholds(self):
        settings = ShadowRuleSettings()

        self.assertEqual(settings.tracking.max_gap_ns, 350_000_000)
        self.assertEqual(settings.stabilization.max_gap_ns, 350_000_000)
        self.assertEqual(settings.fall.max_gap_ns, 350_000_000)
        self.assertEqual(settings.fall.candidate_unknown_tolerance_ns, 0)
        self.assertEqual(settings.fall.candidate_recovery_tolerance_ns, 0)
        self.assertEqual(settings.fall.motion_activation_mode, "paired_vertical")
        self.assertEqual(settings.posture.keypoint_confidence_threshold, 0.5)
        self.assertEqual(settings.tracking.minimum_body_keypoints, 4)
        self.assertEqual(settings.posture.standing_trunk_max_deg, 35.0)

    def test_loads_candidate_unknown_tolerance_as_an_optional_fall_rule(self):
        settings = shadow_rule_settings_from_mapping(
            {"fall": {"candidate_unknown_tolerance_ns": 200_000_000}}
        )

        self.assertEqual(
            settings.fall.candidate_unknown_tolerance_ns,
            200_000_000,
        )

    def test_rejects_negative_candidate_unknown_tolerance(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"candidate_unknown_tolerance_ns": -1}}
            )

    def test_loads_candidate_recovery_tolerance_as_an_optional_fall_rule(self):
        settings = shadow_rule_settings_from_mapping(
            {"fall": {"candidate_recovery_tolerance_ns": 200_000_000}}
        )

        self.assertEqual(
            settings.fall.candidate_recovery_tolerance_ns,
            200_000_000,
        )

    def test_rejects_negative_candidate_recovery_tolerance(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"candidate_recovery_tolerance_ns": -1}}
            )

    def test_loads_single_vertical_motion_activation_mode(self):
        settings = shadow_rule_settings_from_mapping(
            {"fall": {"motion_activation_mode": "single_vertical_cue"}}
        )

        self.assertEqual(settings.fall.motion_activation_mode, "single_vertical_cue")

    def test_rejects_unknown_motion_activation_mode(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"motion_activation_mode": "any_motion"}}
            )

    def test_rejects_invalid_pose_eligibility_count(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(minimum_body_keypoints=9)

    def test_rejects_invalid_posture_angle_range(self):
        with self.assertRaises(ValueError):
            PostureRuleSettings(
                sitting_knee_min_deg=140.0,
                sitting_knee_max_deg=100.0,
            )

    def test_loads_rule_overrides_without_changing_production_defaults(self):
        settings = shadow_rule_settings_from_mapping(
            {
                "tracking": {
                    "pose_eligibility_enabled": False,
                    "association_enabled": False,
                    "max_gap_ns": 200_000_000,
                }
            }
        )

        self.assertFalse(settings.tracking.pose_eligibility_enabled)
        self.assertFalse(settings.tracking.association_enabled)
        self.assertEqual(settings.tracking.max_gap_ns, 200_000_000)
        self.assertEqual(settings.stabilization.max_gap_ns, 350_000_000)
        self.assertEqual(settings.fall.max_gap_ns, 350_000_000)

    def test_rejects_unknown_rule_parameters(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping({"tracking": {"new_max_gap": 500}})

    def test_default_bootstrap_selection_abstains_to_preserve_behavior(self):
        settings = TrackingRuleSettings()

        self.assertEqual(settings.bootstrap_selection_mode, "abstain")
        self.assertEqual(settings.bootstrap_dominance_ratio, 1.3)
        self.assertFalse(settings.multi_track_enabled)
        self.assertEqual(settings.multi_track_min_hits, 3)

    def test_loads_multi_track_overrides_and_rejects_invalid_minimum_hits(self):
        settings = shadow_rule_settings_from_mapping(
            {
                "tracking": {
                    "multi_track_enabled": True,
                    "multi_track_min_hits": 5,
                }
            }
        )

        self.assertTrue(settings.tracking.multi_track_enabled)
        self.assertEqual(settings.tracking.multi_track_min_hits, 5)
        with self.assertRaises(ValueError):
            TrackingRuleSettings(multi_track_min_hits=0)

    def test_loads_dominant_bootstrap_selection_mode(self):
        settings = shadow_rule_settings_from_mapping(
            {
                "tracking": {
                    "bootstrap_selection_mode": "dominant",
                    "bootstrap_dominance_ratio": 1.5,
                }
            }
        )

        self.assertEqual(settings.tracking.bootstrap_selection_mode, "dominant")
        self.assertEqual(settings.tracking.bootstrap_dominance_ratio, 1.5)

    def test_rejects_unknown_bootstrap_selection_mode(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"tracking": {"bootstrap_selection_mode": "largest"}}
            )

    def test_rejects_non_positive_bootstrap_dominance_ratio(self):
        with self.assertRaises(ValueError):
            TrackingRuleSettings(bootstrap_dominance_ratio=0.9)

    def test_recumbent_activation_defaults_off_to_preserve_behavior(self):
        settings = ShadowRuleSettings()

        self.assertFalse(settings.fall.recumbent_activation_enabled)
        self.assertEqual(settings.fall.recumbent_min_descent_ratio, 0.6)

    def test_loads_recumbent_activation_overrides(self):
        settings = shadow_rule_settings_from_mapping(
            {
                "fall": {
                    "recumbent_activation_enabled": True,
                    "recumbent_min_descent_ratio": 0.4,
                }
            }
        )

        self.assertTrue(settings.fall.recumbent_activation_enabled)
        self.assertEqual(settings.fall.recumbent_min_descent_ratio, 0.4)

    def test_rejects_non_positive_recumbent_descent_ratio(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"recumbent_min_descent_ratio": 0.0}}
            )

    def test_pose_gap_tolerance_and_posture_cue_defaults_preserve_behavior(self):
        settings = ShadowRuleSettings()

        self.assertEqual(settings.fall.pose_gap_tolerance_ns, 0)
        self.assertTrue(settings.fall.require_posture_cue)

    def test_loads_pose_gap_and_posture_cue_overrides(self):
        settings = shadow_rule_settings_from_mapping(
            {
                "fall": {
                    "pose_gap_tolerance_ns": 250_000_000,
                    "require_posture_cue": False,
                }
            }
        )

        self.assertEqual(settings.fall.pose_gap_tolerance_ns, 250_000_000)
        self.assertFalse(settings.fall.require_posture_cue)

    def test_rejects_negative_pose_gap_tolerance(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"pose_gap_tolerance_ns": -1}}
            )

    def test_rejects_non_boolean_require_posture_cue(self):
        with self.assertRaises(ValueError):
            shadow_rule_settings_from_mapping(
                {"fall": {"require_posture_cue": "yes"}}
            )


if __name__ == "__main__":
    unittest.main()
