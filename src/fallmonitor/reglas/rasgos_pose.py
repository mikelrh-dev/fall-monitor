"""Características geométricas de pose separadas para cada lado corporal COCO-17."""

from dataclasses import dataclass
import math

from fallmonitor.contracts import Detection, Keypoint


_LEFT_INDICES = (5, 11, 13, 15)
_RIGHT_INDICES = (6, 12, 14, 16)
_MIN_SEGMENT_LENGTH = 1e-6


@dataclass(frozen=True)
class SidePoseFeatures:
    """Características derivadas solo de una cadena hombro-cadera-rodilla-tobillo."""

    shoulder: tuple[float, float] | None
    hip: tuple[float, float] | None
    knee: tuple[float, float] | None
    ankle: tuple[float, float] | None
    trunk_angle_deg: float | None
    hip_angle_deg: float | None
    knee_angle_deg: float | None
    thigh_angle_deg: float | None
    torso_length_px: float | None


@dataclass(frozen=True)
class PoseFeatures:
    """Características de pose por lado más mediciones de la caja del detector."""

    left: SidePoseFeatures
    right: SidePoseFeatures
    bbox_aspect_ratio: float | None
    bbox_height_px: float | None


def _point(keypoint: Keypoint, confidence_threshold: float) -> tuple[float, float] | None:
    if keypoint.confidence < confidence_threshold:
        return None
    return keypoint.x, keypoint.y


def _distance(
    first: tuple[float, float] | None,
    second: tuple[float, float] | None,
) -> float | None:
    if first is None or second is None:
        return None
    length = math.hypot(second[0] - first[0], second[1] - first[1])
    return length if length > _MIN_SEGMENT_LENGTH else None


def _orientation_from_vertical_deg(
    first: tuple[float, float] | None,
    second: tuple[float, float] | None,
) -> float | None:
    length = _distance(first, second)
    if length is None or first is None or second is None:
        return None
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def _joint_angle_deg(
    first: tuple[float, float] | None,
    vertex: tuple[float, float] | None,
    last: tuple[float, float] | None,
) -> float | None:
    if first is None or vertex is None or last is None:
        return None

    first_vector = (first[0] - vertex[0], first[1] - vertex[1])
    last_vector = (last[0] - vertex[0], last[1] - vertex[1])
    first_length = math.hypot(*first_vector)
    last_length = math.hypot(*last_vector)
    if min(first_length, last_length) <= _MIN_SEGMENT_LENGTH:
        return None

    cosine = (
        first_vector[0] * last_vector[0] + first_vector[1] * last_vector[1]
    ) / (first_length * last_length)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _side_features(
    detection: Detection,
    indices: tuple[int, int, int, int],
    confidence_threshold: float,
) -> SidePoseFeatures:
    shoulder_index, hip_index, knee_index, ankle_index = indices
    shoulder = _point(detection.keypoints[shoulder_index], confidence_threshold)
    hip = _point(detection.keypoints[hip_index], confidence_threshold)
    knee = _point(detection.keypoints[knee_index], confidence_threshold)
    ankle = _point(detection.keypoints[ankle_index], confidence_threshold)
    return SidePoseFeatures(
        shoulder=shoulder,
        hip=hip,
        knee=knee,
        ankle=ankle,
        trunk_angle_deg=_orientation_from_vertical_deg(shoulder, hip),
        hip_angle_deg=_joint_angle_deg(shoulder, hip, knee),
        knee_angle_deg=_joint_angle_deg(hip, knee, ankle),
        thigh_angle_deg=_orientation_from_vertical_deg(hip, knee),
        torso_length_px=_distance(shoulder, hip),
    )


def extract_pose_features(
    detection: Detection,
    *,
    confidence_threshold: float = 0.5,
) -> PoseFeatures:
    """Extrae características 2D sensibles a la escala sin tomar puntos prestados entre lados.

    Los ángulos son invariantes a la traslación de la imagen y a la escala uniforme. Las longitudes en píxeles
    siguen disponibles para normalizar mediciones temporales posteriores.
    """
    if (
        isinstance(confidence_threshold, bool)
        or not math.isfinite(confidence_threshold)
        or not 0.0 <= confidence_threshold <= 1.0
    ):
        raise ValueError("confidence_threshold debe ser finito y estar en [0, 1]")

    x1, y1, x2, y2 = detection.bbox
    width = x2 - x1
    height = y2 - y1
    valid_box = all(math.isfinite(value) for value in (x1, y1, x2, y2))

    return PoseFeatures(
        left=_side_features(detection, _LEFT_INDICES, confidence_threshold),
        right=_side_features(detection, _RIGHT_INDICES, confidence_threshold),
        bbox_aspect_ratio=width / height if valid_box and height > 0 else None,
        bbox_height_px=height if valid_box and height > 0 else None,
    )
