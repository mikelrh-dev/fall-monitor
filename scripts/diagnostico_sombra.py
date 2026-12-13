"""Read-only projection of the shadow engine output for the web viewer."""

from fallmonitor.reglas.motor_sombra import ShadowRuleEngine
from fallmonitor.reglas.tipos_evento import ShadowRuleUpdate


def serializar_diagnostico(
    update: ShadowRuleUpdate,
    detections,
    *,
    confidence_threshold: float,
    event_ns: int = 0,
    session_id: str = "diagnostic",
    engine: ShadowRuleEngine | None = None,
    permanencia_por_track=None,
) -> dict:
    """Expose engine outputs and detector inputs without inventing track IDs."""
    track_by_detection = {
        id(track.detection): track for track in update.tracks
    }
    serialized_detections = [
        {
            "bbox": [float(value) for value in detection.bbox],
            "confidence": float(detection.confidence),
            "track_id": (
                track_by_detection[id(detection)].track_id
                if id(detection) in track_by_detection
                else None
            ),
            "keypoints": [
                {
                    "x": float(point.x),
                    "y": float(point.y),
                    "confidence": float(point.confidence),
                }
                for point in detection.keypoints
            ],
        }
        for detection in detections
    ]
    serialized_tracks = [
        {
            "track_id": track.track_id,
            "bbox": [float(value) for value in track.detection.bbox],
            "hits": track.hits,
            "continuous": track.continuous,
            "raw_posture": (
                track.raw_posture.posture.value
                if track.raw_posture is not None
                else None
            ),
            "raw_reason": (
                track.raw_posture.reason
                if track.raw_posture is not None
                else None
            ),
            "stabilized_posture": track.stabilized_posture.posture.value,
            "stabilized_reason": track.stabilized_posture.reason,
            "fall_status": track.fall.status.value,
            "fall_reason": track.fall.reason,
            "fall_event": track.fall.event is not None,
        }
        for track in update.tracks
    ]
    if permanencia_por_track:
        for track, serializado in zip(update.tracks, serialized_tracks):
            permanencia = permanencia_por_track.get(track.track_id)
            if permanencia is None:
                continue
            serializado["permanencia_estado"] = permanencia.actualizacion.status.value
            serializado["permanencia_acreditado_s"] = (
                permanencia.actualizacion.credited_ns / 1e9
            )
            serializado["permanencia_motivo"] = (
                permanencia.observacion.reason or permanencia.actualizacion.reason
            )
            serializado["permanencia_es_suelo"] = (
                permanencia.observacion.state.value == "FLOOR"
            )
    raw = update.raw_posture
    features = raw.features if raw is not None else None
    geometry = None
    motion = None
    if features is not None:
        geometry = {
            "left": _side(features.left),
            "right": _side(features.right),
            "bbox_aspect_ratio": features.bbox_aspect_ratio,
            "bbox_height_px": features.bbox_height_px,
        }
        detection = update.tracking.detection
        if detection is not None:
            sample = ShadowRuleEngine._motion_sample(
                detection,
                raw,
                event_ns=event_ns,
                session_id=session_id,
            )
            if sample is not None:
                motion = {
                    "hip_y": sample.hip_y,
                    "shoulder_y": sample.shoulder_y,
                    "trunk_rotation_deg": sample.trunk_angle_deg,
                    "person_height_px": sample.person_height_px,
                    "event_ns": sample.event_ns,
                    "posture": sample.posture.value,
                }

    return {
        "event_ns": event_ns,
        "detections": serialized_detections,
        "tracks": serialized_tracks,
        "track_id": None,
        "tracking_continuous": update.tracking.continuous,
        "tracking_reason": update.tracking.reason,
        "raw_posture": raw.posture.value if raw is not None else None,
        "raw_reason": raw.reason if raw is not None else None,
        "stabilized_posture": update.stabilized_posture.posture.value,
        "stabilized_reason": update.stabilized_posture.reason,
        "fall_status": update.fall.status.value,
        "fall_reason": update.fall.reason,
        "fall_event": update.fall.event is not None,
        "confidence_threshold": confidence_threshold,
        "geometry": geometry,
        "motion": motion,
        "thresholds": _thresholds(engine),
    }


def _side(features) -> dict:
    return {
        "trunk_angle_deg": features.trunk_angle_deg,
        "hip_angle_deg": features.hip_angle_deg,
        "knee_angle_deg": features.knee_angle_deg,
        "thigh_angle_deg": features.thigh_angle_deg,
        "shoulder": features.shoulder,
        "hip": features.hip,
    }


def _thresholds(engine) -> dict:
    if engine is None:
        return {}
    settings = getattr(engine, "_settings", None)
    if settings is not None:
        # Ruta por settings (motor simple y sombra construyen sus
        # componentes desde estos mismos valores).
        return {
            **{
                f"tracking.{name}": getattr(settings.tracking, name)
                for name in ("min_iou", "max_center_shift", "max_gap_ns")
            },
            **{
                f"stabilizer.{name}": getattr(settings.stabilization, name)
                for name in ("confirmation_ns", "max_gap_ns")
            },
            **{
                f"fall.{name}": getattr(settings.fall, name)
                for name in (
                    "min_motion_window_ns",
                    "max_motion_window_ns",
                    "max_gap_ns",
                    "lying_confirmation_ns",
                    "candidate_timeout_ns",
                    "recovery_ns",
                    "min_descent_ratio",
                    "min_shoulder_speed_ratio_per_s",
                    "min_trunk_rotation_deg",
                    "min_compression_ratio",
                )
            },
        }
    tracker = engine._tracker
    stabilizer = engine._stabilizer
    detector = engine._fall_detector
    return {
        **{
            f"tracking.{name}": getattr(tracker, f"_{name}")
            for name in ("min_iou", "max_center_shift", "max_gap_ns")
        },
        **{
            f"stabilizer.{name}": getattr(stabilizer, f"_{name}")
            for name in ("confirmation_ns", "max_gap_ns")
        },
        **{
            f"fall.{name.removeprefix('_')}": getattr(detector, name)
            for name in (
                "_min_motion_window_ns",
                "_max_motion_window_ns",
                "_max_gap_ns",
                "_lying_confirmation_ns",
                "_candidate_timeout_ns",
                "_recovery_ns",
                "_min_descent_ratio",
                "_min_shoulder_speed_ratio_per_s",
                "_min_trunk_rotation_deg",
                "_min_compression_ratio",
            )
        },
    }
