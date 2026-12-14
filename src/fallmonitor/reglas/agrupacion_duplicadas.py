"""Agrupación conservadora de detecciones duplicadas del mismo cuerpo.

Dos detecciones se consideran duplicadas solo con evidencia conjunta:
solapamiento de caja suficiente y keypoints comunes coincidentes (distancia
media normalizada por la diagonal común). Sin evidencia suficiente no se
agrupa nada (abstención): el comportamiento es el actual. La agrupación
conserva la detección de mayor confianza; nunca fusiona tracks ni estados.
"""

from __future__ import annotations

import math
from typing import Sequence

from fallmonitor.contracts import Detection
from fallmonitor.reglas.postura import intersection_over_union

# Confianza mínima para que un keypoint cuente como evidencia común. Es un
# criterio de agrupación, no el umbral de postura del perfil.
KCONF_MIN_COMUN = 0.15


def _distancia_kp_norm(d1: Detection, d2: Detection, min_common: int) -> float | None:
    comunes = [
        (k1, k2)
        for k1, k2 in zip(d1.keypoints, d2.keypoints)
        if k1.confidence >= KCONF_MIN_COMUN and k2.confidence >= KCONF_MIN_COMUN
    ]
    if len(comunes) < min_common:
        return None
    diagonal = math.hypot(
        max(d1.bbox[2], d2.bbox[2]) - min(d1.bbox[0], d2.bbox[0]),
        max(d1.bbox[3], d2.bbox[3]) - min(d1.bbox[1], d2.bbox[1]),
    )
    if diagonal <= 0:
        return None
    media = sum(
        math.hypot(k1.x - k2.x, k1.y - k2.y) for k1, k2 in comunes
    ) / len(comunes)
    return media / diagonal


def es_duplicada(
    d1: Detection,
    d2: Detection,
    *,
    iou_min: float,
    dist_max: float,
    min_common: int,
) -> bool:
    """True solo si ambas evidencias (caja y keypoints) coinciden."""
    if intersection_over_union(d1.bbox, d2.bbox) < iou_min:
        return False
    dist = _distancia_kp_norm(d1, d2, min_common)
    return dist is not None and dist <= dist_max


def agrupar_duplicadas(
    detecciones: Sequence[Detection],
    *,
    iou_min: float,
    dist_max: float,
    min_common: int,
) -> tuple[Detection, ...]:
    """Conserva la detección más confiable de cada grupo inequívoco."""
    conservadas: list[Detection] = []
    for det in sorted(detecciones, key=lambda d: -d.confidence):
        if not any(
            es_duplicada(
                det, kept, iou_min=iou_min, dist_max=dist_max, min_common=min_common
            )
            for kept in conservadas
        ):
            conservadas.append(det)
    return tuple(conservadas)
