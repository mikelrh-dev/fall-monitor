"""Selección de track primario opt-in por calidad de pose (C5).

Replica la regla actual (`_FALL_RANK`, área de bbox) como modo "area" y
añade "pose_quality": tras el rango de caída, desempata la calidad corporal
(fracción de keypoints fiables) antes que el área. Función pura sobre
objetos con `.fall.status` y `.detection` (p. ej. TrackRuleUpdate); el
motor actual no la usa hasta su activación opt-in medida.
"""

from fallmonitor.contracts import Detection
from fallmonitor.reglas.evento_caida import FallStatus

_RANK = {FallStatus.NORMAL: 0, FallStatus.CANDIDATE: 1, FallStatus.CONFIRMED: 2}
_UMBRAL_FIABLE = 0.5
_LADOS_INDICES = (5, 6, 11, 12, 13, 14, 15, 16)


def calidad_pose(detection: Detection) -> float:
    """Calidad corporal en [0,1]: fiables globales y de lados hombro/pierna."""
    kps = detection.keypoints
    if not kps:
        return 0.0
    frac = sum(1 for kp in kps if kp.confidence >= _UMBRAL_FIABLE) / len(kps)
    lados = sum(1 for i in _LADOS_INDICES
                if i < len(kps) and kps[i].confidence >= _UMBRAL_FIABLE) / len(_LADOS_INDICES)
    return 0.5 * frac + 0.5 * lados


def _area(detection: Detection) -> float:
    x1, y1, x2, y2 = detection.bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def elegir_primaria(actualizaciones, *, modo: str = "area"):
    """Índice de la actualización primaria según el modo declarado."""
    if not actualizaciones:
        return None
    if modo == "area":
        clave = lambda u: (_RANK[u.fall.status], _area(u.detection))  # noqa: E731
    elif modo == "pose_quality":
        clave = lambda u: (_RANK[u.fall.status], calidad_pose(u.detection),  # noqa: E731
                           _area(u.detection))
    else:
        raise ValueError(f"modo de selección desconocido: {modo!r}")
    mejor = max(range(len(actualizaciones)), key=lambda i: clave(actualizaciones[i]))
    return mejor
