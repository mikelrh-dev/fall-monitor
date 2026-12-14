"""Contratos de datos compartidos por el núcleo de `fallmonitor`.

Este módulo fija las estructuras compartidas (`FramePacket`, detecciones,
`Observation` y evento de permanencia) y el lector de trazas sintéticas en
formato JSONL. Una traza no transporta imágenes: solo estados y marcas de
tiempo, para poder probar la CLI y el núcleo sin cámara ni backend de visión.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

TRACE_SCHEMA_VERSION = 1

# Estados de entrada del temporizador. No son resultados del modelo:
# describen la observación ya interpretada por la geometría.
class State(str, Enum):
    """Estados posibles de una observación por fotograma."""
    FLOOR = "FLOOR"
    CLEAR_UPRIGHT = "CLEAR_UPRIGHT"
    CLEAR_OTHER = "CLEAR_OTHER"
    UNKNOWN = "UNKNOWN"


class ContractError(ValueError):
    """Violación de un contrato de datos (frame, detección u observación)."""


def _es_numero(valor: object) -> bool:
    # `bool` es subclase de `int`; un booleano nunca es una coordenada válida.
    return isinstance(valor, (int, float)) and not isinstance(valor, bool)


def _entero_no_negativo(valor: object, campo: str) -> int:
    if not isinstance(valor, int) or isinstance(valor, bool) or valor < 0:
        raise ContractError(f"{campo} debe ser un entero no negativo, no {valor!r}")
    return valor


@dataclass(frozen=True)
class FramePacket:
    """Imagen con su identidad y sus dos relojes.

    `event_ns` es el reloj causal que usa el temporizador. `received_ns` es la
    marca monotónica de recepción y solo sirve para instrumentar latencia.
    `source_time_ns` solo se rellena si el backend aporta una marca fiable.
    """

    frame_id: int
    event_ns: int
    received_ns: int
    image: object | None = None
    source_time_ns: int | None = None
    source_time_origin: str | None = None

    def __post_init__(self) -> None:
        _entero_no_negativo(self.frame_id, "frame_id")
        _entero_no_negativo(self.event_ns, "event_ns")
        _entero_no_negativo(self.received_ns, "received_ns")
        if self.source_time_ns is not None:
            _entero_no_negativo(self.source_time_ns, "source_time_ns")
            if not self.source_time_origin:
                raise ContractError(
                    "source_time_ns exige indicar su procedencia "
                    "(source_time_origin)"
                )


@dataclass(frozen=True)
class Keypoint:
    """Punto de pose con su confianza, en píxeles de la imagen original."""

    x: float
    y: float
    confidence: float

    def __post_init__(self) -> None:
        for campo in ("x", "y", "confidence"):
            if not _es_numero(getattr(self, campo)) or not math.isfinite(
                getattr(self, campo)
            ):
                raise ContractError(f"keypoint.{campo} no es un número finito")
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("keypoint.confidence debe estar en [0, 1]")


@dataclass(frozen=True)
class Detection:
    """Una detección de persona: caja y 17 puntos del mismo índice."""

    bbox: tuple[float, float, float, float]
    confidence: float
    keypoints: tuple[Keypoint, ...]

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ContractError("bbox debe tener cuatro coordenadas")
        for valor in self.bbox:
            if not _es_numero(valor):
                raise ContractError("bbox contiene un valor no numérico")
        if not math.isfinite(self.confidence):
            raise ContractError("detection.confidence no es finita")
        if len(self.keypoints) != 17:
            raise ContractError(
                f"se esperaban 17 keypoints y llegaron {len(self.keypoints)}"
            )
        x1, y1, x2, y2 = self.bbox
        if not (x2 > x1 and y2 > y1):
            raise ContractError("bbox finita y no degenerada: se requiere x2>x1 e y2>y1")

    @property
    def width(self) -> float:
        """Devuelve el ancho."""
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        """Devuelve el alto."""
        return self.bbox[3] - self.bbox[1]

    @property
    def bottom_center(self) -> tuple[float, float]:
        """Centro inferior de la caja, en píxeles de la imagen original."""
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, y2)


@dataclass(frozen=True)
class Observation:
    """Estado interpretado de una asociación en un instante concreto."""

    event_ns: int
    session_id: str
    episode_key: str
    state: State
    reason: str | None = None

    def __post_init__(self) -> None:
        _entero_no_negativo(self.event_ns, "event_ns")
        if not self.session_id:
            raise ContractError("observation.session_id no puede estar vacío")
        if not self.episode_key:
            raise ContractError("observation.episode_key no puede estar vacío")
        if not isinstance(self.state, State):
            raise ContractError(f"estado desconocido: {self.state!r}")


@dataclass(frozen=True)
class FloorPersistenceEvent:
    """Aviso único por episodio: «Permanencia en suelo»."""

    event_ns: int
    session_id: str
    episode_key: str
    message: str = "Permanencia en suelo"

    def __post_init__(self) -> None:
        _entero_no_negativo(self.event_ns, "event_ns")
        if not self.session_id:
            raise ContractError("event.session_id no puede estar vacío")
        if not self.episode_key:
            raise ContractError("event.episode_key no puede estar vacío")


@dataclass(frozen=True)
class TraceHeader:
    """Cabecera de una traza: metadatos de la sesión registrada."""
    schema_version: int
    session_id: str
    start_ns: int
    time_base: str
    description: str | None = None


@dataclass(frozen=True)
class Trace:
    """Traza sintética ya validada."""

    header: TraceHeader
    observations: tuple[Observation, ...]
    source_path: Path

    @property
    def duration_ns(self) -> int:
        """Duración total de la traza en nanosegundos."""
        if not self.observations:
            return 0
        return self.observations[-1].event_ns - self.header.start_ns

    def counts_by_state(self) -> dict[str, int]:
        """Cuenta las observaciones por estado."""
        recuento = {estado.value: 0 for estado in State}
        for observacion in self.observations:
            recuento[observacion.state.value] += 1
        return recuento


def _linea_json(linea: str, numero: int, ruta: Path) -> dict:
    try:
        registro = json.loads(linea)
    except json.JSONDecodeError as error:
        raise ContractError(
            f"{ruta}: línea {numero} no es JSON válido: {error.msg}"
        ) from error
    if not isinstance(registro, dict):
        raise ContractError(f"{ruta}: línea {numero} no es un objeto JSON")
    return registro


def read_trace(ruta: Path) -> Trace:
    """Lee y valida una traza JSONL: cabecera única y observaciones ordenadas."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ContractError(f"no existe la traza: {ruta}")

    lineas = [
        (numero, linea.strip())
        for numero, linea in enumerate(
            ruta.read_text(encoding="utf-8").splitlines(), start=1
        )
        if linea.strip()
    ]
    if not lineas:
        raise ContractError(f"{ruta}: la traza está vacía; falta la cabecera")

    numero, primera = lineas[0]
    registro = _linea_json(primera, numero, ruta)
    if registro.get("type") != "header":
        raise ContractError(
            f"{ruta}: la primera línea debe ser la cabecera "
            f"('type': 'header'), no {registro.get('type')!r}"
        )

    version = registro.get("schema_version")
    if version != TRACE_SCHEMA_VERSION:
        raise ContractError(
            f"{ruta}: schema_version de traza no soportada: {version!r} "
            f"(se esperaba {TRACE_SCHEMA_VERSION})"
        )
    session_id = registro.get("session_id")
    if not isinstance(session_id, str) or not session_id:
        raise ContractError(f"{ruta}: cabecera sin session_id válido")
    start_ns = registro.get("start_ns")
    if not isinstance(start_ns, int) or isinstance(start_ns, bool) or start_ns < 0:
        raise ContractError(f"{ruta}: cabecera sin start_ns entero no negativo")
    time_base = registro.get("time_base")
    if not isinstance(time_base, str) or not time_base:
        raise ContractError(f"{ruta}: cabecera sin time_base")

    cabecera = TraceHeader(
        schema_version=version,
        session_id=session_id,
        start_ns=start_ns,
        time_base=time_base,
        description=registro.get("description"),
    )

    observaciones: list[Observation] = []
    anterior_ns = -1
    anterior_frame = -1
    for numero, linea in lineas[1:]:
        registro = _linea_json(linea, numero, ruta)
        if registro.get("type") != "observation":
            raise ContractError(
                f"{ruta}: línea {numero} con tipo desconocido "
                f"{registro.get('type')!r}"
            )

        frame_id = registro.get("frame_id")
        if not isinstance(frame_id, int) or isinstance(frame_id, bool) or frame_id < 0:
            raise ContractError(f"{ruta}: línea {numero} sin frame_id válido")
        event_ns = registro.get("event_ns")
        if not isinstance(event_ns, int) or isinstance(event_ns, bool):
            raise ContractError(f"{ruta}: línea {numero} sin event_ns entero")
        if event_ns < start_ns:
            raise ContractError(
                f"{ruta}: línea {numero} anterior al inicio de la traza"
            )
        if event_ns <= anterior_ns:
            raise ContractError(
                f"{ruta}: línea {numero} con event_ns no creciente "
                f"({event_ns} <= {anterior_ns})"
            )
        if frame_id <= anterior_frame:
            raise ContractError(
                f"{ruta}: línea {numero} con frame_id no creciente "
                f"({frame_id} <= {anterior_frame})"
            )

        estado_bruto = registro.get("state")
        try:
            estado = State(estado_bruto)
        except ValueError as error:
            raise ContractError(
                f"{ruta}: línea {numero}: estado desconocido {estado_bruto!r}"
            ) from error

        motivo = registro.get("reason")
        if motivo is not None and not isinstance(motivo, str):
            raise ContractError(f"{ruta}: línea {numero}: reason debe ser texto")

        try:
            observacion = Observation(
                event_ns=event_ns,
                session_id=session_id,
                episode_key=registro.get("episode_key") or "demo",
                state=estado,
                reason=motivo,
            )
        except ContractError as error:
            raise ContractError(f"{ruta}: línea {numero}: {error}") from error

        observaciones.append(observacion)
        anterior_ns = event_ns
        anterior_frame = frame_id

    return Trace(
        header=cabecera,
        observations=tuple(observaciones),
        source_path=ruta,
    )
