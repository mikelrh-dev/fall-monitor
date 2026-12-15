"""Proyección de solo lectura de la salida del motor sombra para el visor web."""

from fallmonitor.reglas.tipos_evento import ShadowRuleUpdate


def serializar_diagnostico(
    update: ShadowRuleUpdate,
    detections,
    *,
    confidence_threshold: float,
    event_ns: int = 0,
    session_id: str = "diagnostic",
    engine=None,
    permanencia_por_track=None,
) -> dict:
    """Expone las salidas del motor y las entradas del detector sin inventar IDs de track."""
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
    resumen_filtro = getattr(engine, "resumen_filtro", None)
    if resumen_filtro is not None:
        for track, serializado in zip(update.tracks, serialized_tracks):
            resumen = resumen_filtro(track.track_id, event_ns)
            if resumen:
                serializado.update(
                    {f"filtro_{clave}": valor for clave, valor in resumen.items()})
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
            # Misma agregación que hacía ShadowRuleEngine._motion_sample,
            # sin depender del motor acumulativo: lados visibles con
            # hombro/cadera/tronco, medias por lado visible.
            lados = (features.left, features.right)
            visibles = [
                lado
                for lado in lados
                if lado.shoulder is not None
                and lado.hip is not None
                and lado.trunk_angle_deg is not None
            ]
            altura = features.bbox_height_px
            torsos = [
                lado.torso_length_px
                for lado in visibles
                if lado.torso_length_px is not None
            ]
            if visibles and altura and altura > 0.0 and torsos:
                motion = {
                    "hip_y": sum(lado.hip[1] for lado in visibles) / len(visibles),
                    "shoulder_y": sum(lado.shoulder[1] for lado in visibles) / len(visibles),
                    "trunk_rotation_deg": sum(
                        lado.trunk_angle_deg for lado in visibles
                    ) / len(visibles),
                    "person_height_px": altura,
                    "event_ns": event_ns,
                    "posture": raw.posture.value,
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
    """Umbrales del motor para el diagnóstico web, leídos de sus ajustes; {} si no hay motor."""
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
