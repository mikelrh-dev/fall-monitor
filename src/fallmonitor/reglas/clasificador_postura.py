"""Conservative static posture classification, independent of floor timing."""

from dataclasses import dataclass
from enum import Enum

from fallmonitor.contracts import Detection
from fallmonitor.reglas.configuracion import PostureRuleSettings
from fallmonitor.reglas.rasgos_pose import (
    PoseFeatures,
    SidePoseFeatures,
    extract_pose_features,
)


class Posture(str, Enum):
    """Etiquetas de postura que produce el clasificador."""
    STANDING = "STANDING"
    SITTING = "SITTING"
    LYING = "LYING"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class PostureResult:
    """Resultado de clasificar una detección: postura y confianza."""
    posture: Posture
    reason: str | None
    features: PoseFeatures


def _relative_margin(value: float, minimum: float) -> float | None:
    """(value-minimum)/minimum, or None when the threshold cannot scale."""
    if minimum <= 0:
        return None
    return (value - minimum) / minimum


def _lying_matches(
    trunk: float, bbox_aspect_ratio: float, settings: PostureRuleSettings
) -> bool:
    """LYING gate for one side.

    Default (score disabled): hard conjunction of both thresholds.
    Experimental score: relative margins may compensate each other
    (mean >= tau) as long as neither falls below the floor. With tau=0 the
    score is a superset of the conjunction bounded by the floor.
    """
    if settings.lying_score_enabled:
        trunk_margin = _relative_margin(trunk, settings.lying_trunk_min_deg)
        aspect_margin = _relative_margin(
            bbox_aspect_ratio, settings.lying_bbox_aspect_min
        )
        if trunk_margin is not None and aspect_margin is not None:
            return (
                trunk_margin >= settings.lying_score_floor
                and aspect_margin >= settings.lying_score_floor
                and (trunk_margin + aspect_margin) / 2.0 >= settings.lying_score_tau
            )
    return (
        trunk >= settings.lying_trunk_min_deg
        and bbox_aspect_ratio >= settings.lying_bbox_aspect_min
    )


def _is_bent_over(side: SidePoseFeatures, settings: PostureRuleSettings) -> bool:
    """Bent-over signature: vertical thigh, straight knee, flexed hip.

    Reuses existing thresholds (standing thigh/knee, sitting hip max): a
    person pitched forward over their legs passes the LYING trunk gate but
    is not lying. A measurement found this signature in 4.7% of
    LYING-classified detections in not-fallen events.
    """
    if None in (side.thigh_angle_deg, side.knee_angle_deg, side.hip_angle_deg):
        return False
    return (
        side.thigh_angle_deg <= settings.standing_thigh_max_deg
        and side.knee_angle_deg >= settings.standing_knee_min_deg
        and side.hip_angle_deg <= settings.sitting_hip_max_deg
    )


def _classify_side(
    side: SidePoseFeatures,
    bbox_aspect_ratio: float | None,
    settings: PostureRuleSettings,
) -> Posture | None:
    trunk = side.trunk_angle_deg
    if trunk is None or bbox_aspect_ratio is None:
        return None

    if _lying_matches(trunk, bbox_aspect_ratio, settings):
        if settings.bent_over_abstains_lying and _is_bent_over(side, settings):
            return Posture.UNKNOWN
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
        # Opt-in tie-break: a LYING side with enough trunk margin wins over
        # a conflicting STANDING/SITTING side. Off by default; margin
        # unmeasurable abstains as before.
        if (
            active_settings.lying_wins_side_conflict
            and Posture.LYING in side_results
        ):
            lying_side = (
                features.left
                if side_assessments[0] is Posture.LYING
                else features.right
            )
            trunk = lying_side.trunk_angle_deg
            margin = (
                _relative_margin(trunk, active_settings.lying_trunk_min_deg)
                if trunk is not None
                else None
            )
            if (
                margin is not None
                and margin >= active_settings.lying_conflict_min_trunk_margin
            ):
                return PostureResult(Posture.LYING, None, features)
        # Opt-in sentado asimétrico: un lado SITTING completo gana a un
        # lado STANDING (pierna extendida al sentarse). Nunca gana a LYING.
        if (
            active_settings.sitting_wins_side_conflict
            and set(side_results) == {Posture.STANDING, Posture.SITTING}
        ):
            return PostureResult(Posture.SITTING, None, features)
        return PostureResult(Posture.UNKNOWN, "lados_en_conflicto", features)
    return PostureResult(side_results[0], None, features)
