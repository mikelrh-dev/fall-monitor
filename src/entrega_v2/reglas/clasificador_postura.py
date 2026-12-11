"""Conservative static posture classification, independent of floor timing."""

from dataclasses import dataclass
from enum import Enum

from entrega_v2.contracts import Detection
from entrega_v2.reglas.configuracion import PostureRuleSettings
from entrega_v2.reglas.rasgos_pose import (
    PoseFeatures,
    SidePoseFeatures,
    extract_pose_features,
)


class Posture(str, Enum):
    STANDING = "STANDING"
    SITTING = "SITTING"
    LYING = "LYING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PostureResult:
    posture: Posture
    reason: str | None
    features: PoseFeatures


def _classify_side(
    side: SidePoseFeatures,
    bbox_aspect_ratio: float | None,
    settings: PostureRuleSettings,
) -> Posture | None:
    trunk = side.trunk_angle_deg
    if trunk is None or bbox_aspect_ratio is None:
        return None

    if (
        trunk >= settings.lying_trunk_min_deg
        and bbox_aspect_ratio >= settings.lying_bbox_aspect_min
    ):
        return Posture.LYING

    angles = (side.knee_angle_deg, side.hip_angle_deg, side.thigh_angle_deg)
    if any(angle is None for angle in angles):
        return None
    knee, hip, thigh = angles
    if (
        trunk <= settings.standing_trunk_max_deg
        and knee >= settings.standing_knee_min_deg
        and hip >= settings.standing_hip_min_deg
        and thigh <= settings.standing_thigh_max_deg
    ):
        return Posture.STANDING
    if (
        trunk <= settings.sitting_trunk_max_deg
        and settings.sitting_knee_min_deg <= knee <= settings.sitting_knee_max_deg
        and settings.sitting_hip_min_deg <= hip <= settings.sitting_hip_max_deg
        and thigh >= settings.sitting_thigh_min_deg
    ):
        return Posture.SITTING
    return Posture.UNKNOWN


def classify_posture(
    detection: Detection,
    *,
    confidence_threshold: float | None = None,
    settings: PostureRuleSettings | None = None,
) -> PostureResult:
    """Classify a single pose; uncertain or conflicting evidence abstains.

    Initial thresholds are conservative hypotheses, not calibrated operating
    limits. A LYING result is not evidence of floor contact or a fall event.
    """
    active_settings = settings or PostureRuleSettings()
    if confidence_threshold is not None:
        active_settings = PostureRuleSettings(
            **{
                **active_settings.__dict__,
                "keypoint_confidence_threshold": confidence_threshold,
            }
        )
    features = extract_pose_features(
        detection,
        confidence_threshold=active_settings.keypoint_confidence_threshold,
    )
    side_assessments = (
        _classify_side(features.left, features.bbox_aspect_ratio, active_settings),
        _classify_side(features.right, features.bbox_aspect_ratio, active_settings),
    )
    side_results = tuple(
        result
        for result in side_assessments
        if result is not None and result is not Posture.UNKNOWN
    )

    if not side_results:
        reason = (
            "evidencia_ambigua"
            if any(result is Posture.UNKNOWN for result in side_assessments)
            else "evidencia_insuficiente"
        )
        return PostureResult(Posture.UNKNOWN, reason, features)
    if len(set(side_results)) != 1:
        return PostureResult(Posture.UNKNOWN, "lados_en_conflicto", features)
    return PostureResult(side_results[0], None, features)
