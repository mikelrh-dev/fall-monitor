"""Compatibilidad: alias del paquete renombrado a `fallmonitor`.

El paquete pasó a llamarse `fallmonitor` (ver
`docs/entrega_academica/PLAN_REESTRUCTURACION_SRC.md`). Este shim registra
cada submódulo histórico `entrega_v2.<modulo>` como el *mismo* objeto
módulo que su equivalente `fallmonitor.<modulo>`, para que los experimentos
y el archivo histórico sigan importando por el nombre viejo sin duplicar
clases ni estado. La superficie de entrega ya importa por el nombre nuevo;
el shim se retirará cuando ese código histórico se archive o se actualice.
"""

import importlib as _importlib
import sys as _sys

import fallmonitor as _fallmonitor

_SUBMODULOS = [
    "app",
    "cli",
    "config",
    "contracts",
    "evaluation",
    "pose",
    "source",
    "telemetry",
    "experimentacion",
    "experimentacion.dataset_temporal",
    "experimentacion.evaluacion",
    "experimentacion.fuentes_video",
    "experimentacion.predicciones",
    "experimentacion.prediction_cache",
    "reglas",
    "reglas.agrupacion_duplicadas",
    "reglas.clasificador_postura",
    "reglas.configuracion",
    "reglas.evaluation_rules",
    "reglas.evento_caida",
    "reglas.filtro_estatico",
    "reglas.geometria_compartida",
    "reglas.motor_simple",
    "reglas.motor_sombra",
    "reglas.permanencia",
    "reglas.permanencia_multi",
    "reglas.postura",
    "reglas.rasgos_pose",
    "reglas.resolucion_perfiles",
    "reglas.seguimiento_postura",
    "reglas.seleccion_primaria",
    "reglas.sincronia_operativa",
    "reglas.zonas_superficie",
]

for _nombre in _SUBMODULOS:
    _modulo = _importlib.import_module(f"fallmonitor.{_nombre}")
    _sys.modules.setdefault(f"entrega_v2.{_nombre}", _modulo)
    _padre_nombre, _, _hijo = _nombre.rpartition(".")
    _padre = (
        _sys.modules[f"entrega_v2.{_padre_nombre}"]
        if _padre_nombre
        else _sys.modules[__name__]
    )
    setattr(_padre, _hijo, _modulo)

__version__ = _fallmonitor.__version__
__all__ = ["__version__"]
