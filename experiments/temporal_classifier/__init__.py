"""Experimental temporal-classifier research package.

This package is intentionally isolated from the deployed rule engine: it only
reads cached predictions and reuses current components through read-only
imports. Nothing here is wired into the web/camera viewers.
"""

from .caracteristicas import ObservacionPose, extraer_caracteristicas_track
from .clasificadores import (
    agregar_puntuaciones_evento,
    comprobar_sin_fugas,
    crear_modelo,
    especificacion_red_temporal,
    metricas_evento,
)
from .ventanas import VentanaTemporal, extraer_filas_ventanas, generar_ventanas

__all__ = [
    "ObservacionPose",
    "VentanaTemporal",
    "agregar_puntuaciones_evento",
    "comprobar_sin_fugas",
    "crear_modelo",
    "especificacion_red_temporal",
    "extraer_caracteristicas_track",
    "extraer_filas_ventanas",
    "generar_ventanas",
    "metricas_evento",
]
