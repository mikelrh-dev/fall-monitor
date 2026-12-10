"""Conservative static posture classification, independent of floor timing."""

from dataclasses import dataclass
from enum import Enum

from entrega_v2.contracts import Detection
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
) -> Posture | None:
    trunk = side.trunk_angle_deg
    if trunk is None or bbox_aspect_ratio is None:
        return None

    if trunk >= 65.0 and bbox_aspect_ratio >= 1.0:
        return Posture.LYING

    angles = (side.knee_angle_deg, side.hip_angle_deg, side.thigh_angle_deg)
    if any(angle is None for angle in angles):
        return None
    knee, hip, thigh = angles
    if trunk <= 35.0 and knee >= 150.0 and hip >= 150.0 and thigh <= 35.0:
        return Posture.STANDING
    if (
        trunk <= 45.0
        and 65.0 <= knee <= 135.0
        and 55.0 <= hip <= 135.0
        and thigh >= 50.0
    ):
        return Posture.SITTING
    return Posture.UNKNOWN


def classify_posture(
    detection: Detection,
    *,
    confidence_threshold: float = 0.5,
) -> PostureResult:
    """Classify a single pose; uncertain or conflicting evidence abstains.

    Initial thresholds are conservative hypotheses, not calibrated operating
    limits. A LYING result is not evidence of floor contact or a fall event.
    """
    features = extract_pose_features(
        detection,
        confidence_threshold=confidence_threshold,
    )
    side_results = tuple(
        result
        for result in (
            _classify_side(features.left, features.bbox_aspect_ratio),
            _classify_side(features.right, features.bbox_aspect_ratio),
        )
        if result is not None
    )

    if not side_results:
        return PostureResult(Posture.UNKNOWN, "evidencia_insuficiente", features)
    if any(result is Posture.UNKNOWN for result in side_results):
        return PostureResult(Posture.UNKNOWN, "evidencia_ambigua", features)
    if len(set(side_results)) != 1:
        return PostureResult(Posture.UNKNOWN, "lados_en_conflicto", features)
    return PostureResult(side_results[0], None, features)
