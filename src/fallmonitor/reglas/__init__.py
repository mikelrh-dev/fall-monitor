"""Motor de reglas del sistema: postura por fotograma y permanencia en el suelo.

Son dos piezas independientes y en este orden:

- `postura`: convierte una detección de pose en un estado (`FLOOR`,
  `CLEAR_UPRIGHT`, `CLEAR_OTHER`, `UNKNOWN`), mide la calidad de los puntos y
  mantiene la continuidad local del episodio.
- `permanencia`: acumula evidencia causal de ese estado y emite un único aviso
  cuando se sostiene 120 s; también decide cuándo rearma.

Ninguna de las dos mira la sala: el suelo es el fotograma completo, así que el
mismo motor sirve en cualquier habitación y resolución.

Se reexporta aquí lo público para que el resto del paquete y los visores
importen por una sola puerta (`from fallmonitor.reglas import ...`) y no
dependan de cómo estén repartidos los módulos por dentro.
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
