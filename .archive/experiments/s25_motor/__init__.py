"""Experimental S25 motor-optimisation glue (O1).

Isolated experiment-side infrastructure: it reads cached predictions and
reuses the real visor rule engine through read-only imports. Nothing here
is wired into the deployed viewers or modifies ``src/``.
"""

from .trazar_cache_tracks import (
    configuracion_con_overlay,
    motor_con_overlay,
    trazar_cache,
    trazar_evento,
)

__all__ = [
    "configuracion_con_overlay",
    "motor_con_overlay",
    "trazar_cache",
    "trazar_evento",
]
