"""Prototipo desacoplado de contexto de superficie (opt-in, experimental).

Contrato: un proveedor inyectado (detector ligero de muebles ejecutado en
otro hilo/proceso a baja frecuencia) publica `ContextoSuperficie` con
caducidad. El consumidor obtiene una COVARIABLE informativa sobre la
relación espacial cadera-mueble. Reglas duras del prototipo:

- Sin calibración manual y sin depender de la cámara concreta: las clases se
  resuelven desde `model.names` del detector candidato en su construcción
  (nunca índices COCO hardcodeados aquí).
- Caducidad temporal: contexto vencido = SIN_COBERTURA (abstención).
- Incertidumbre (confianza baja, proveedor absteniéndose, movimiento de
  cámara declarado): SIN_COBERTURA, jamás se inventa contexto.
- Solapamiento 2D cadera-en-bbox NO implica contacto físico ni superficie
  de reposo: se etiqueta literalmente `hip_en_bbox:<clase>`.
- NUNCA veto: ningún consumidor de este prototipo puede suprimir una
  confirmación de caída por el contexto (ver `registrar_covariable`).

Este módulo no importa ultralytics ni ejecuta inferencia: el proveedor real
(primera línea futura, con autorización) implementaría `ProveedorContexto`.
"""

from dataclasses import dataclass
from typing import Protocol

CLASES_MUEBLE = ("bed", "couch", "chair")
CONFIANZA_MIN_DEFECTO = 0.35
TTL_DEFECTO_NS = 2_000_000_000


@dataclass(frozen=True)
class DeteccionMueble:
    clase: str
    bbox_xyxy: tuple[float, float, float, float]
    confianza: float


@dataclass(frozen=True)
class ContextoSuperficie:
    estado: str  # "OK" | "ABSTENER"
    muebles: tuple[DeteccionMueble, ...]
    timestamp_ns: int
    caduca_ns: int
    motivo: str | None = None

    def vigente(self, timestamp_ns: int) -> bool:
        return self.estado == "OK" and timestamp_ns <= self.caduca_ns


class ProveedorContexto(Protocol):
    """Proveedor inyectado: publica contexto sin acoplar este módulo a YOLO."""

    def obtener(self, timestamp_ns: int) -> ContextoSuperficie:
        ...


def relacion_hip_mueble(hip_xy, contexto: ContextoSuperficie | None,
                        timestamp_ns: int, *, ttl_ns: int = TTL_DEFECTO_NS,
                        confianza_min: float = CONFIANZA_MIN_DEFECTO) -> str:
    """Covariable espacial: SIN_COBERTURA | HIP_EN_BBOX:<clase> | FUERA_DE_MUEBLES.

    `hip_xy` en píxeles de imagen; la pertenencia es al bbox 2D, sin afirmar
    contacto físico. Contexto vencido/ausente/abstención => SIN_COBERTURA.
    """
    if contexto is None or not contexto.vigente(timestamp_ns):
        return "SIN_COBERTURA"
    x, y = hip_xy
    for mueble in contexto.muebles:
        if mueble.confianza < confianza_min or mueble.clase not in CLASES_MUEBLE:
            continue
        x1, y1, x2, y2 = mueble.bbox_xyxy
        if x1 <= x <= x2 and y1 <= y <= y2:
            return f"HIP_EN_BBOX:{mueble.clase}"
    return "FUERA_DE_MUEBLES"


def registrar_covariable(hip_xy, contexto, timestamp_ns, **kw) -> dict:
    """Ejemplo de consumo correcto: registra la covariable, jamás veta.

    Devuelve un registro informativo; la decisión de caída NO pasa por aquí.
    """
    return {"covariable_superficie": relacion_hip_mueble(hip_xy, contexto, timestamp_ns, **kw),
            "veto_aplicado": False}
