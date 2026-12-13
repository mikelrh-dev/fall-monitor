"""Puerta pública de las reglas de geometría y permanencia.

Se reexporta aquí lo público de `postura` y `permanencia` para que el resto
del paquete y los visores importen por una sola puerta
(`from fallmonitor.reglas import ...`) y no dependan de cómo estén
repartidos los módulos por dentro.

- `postura`: criterios y evaluación geométrica de una detección; decide el
  estado por fotograma (`FLOOR`, `CLEAR_UPRIGHT`, `CLEAR_OTHER`, `UNKNOWN`).
- `permanencia`: temporizador causal que acumula evidencia `FLOOR` y emite
  como máximo un aviso por episodio; también decide cuándo rearma.

Ninguna de las dos mira la sala: el suelo es el fotograma completo, así que
el mismo motor sirve en cualquier habitación y resolución.
"""

from fallmonitor.reglas.permanencia import (
    FloorTimer,
    TimerError,
    TimerStatus,
    TimerUpdate,
)
from fallmonitor.reglas.postura import (
    CRITERIOS_AGNOSTICOS,
    GeometryCriteria,
    GeometryError,
    GeometryEvaluator,
    intersection_over_union,
    leg_extension,
    trunk_angle_from_vertical_deg,
)

__all__ = [
    "CRITERIOS_AGNOSTICOS",
    "FloorTimer",
    "GeometryCriteria",
    "GeometryError",
    "GeometryEvaluator",
    "TimerError",
    "TimerStatus",
    "TimerUpdate",
    "intersection_over_union",
    "leg_extension",
    "trunk_angle_from_vertical_deg",
]
