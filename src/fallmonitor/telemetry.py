"""Telemetría local de tiempos y salud (S2, S5).

Registra recepción, inicio y fin de inferencia y publicación, además de
descartes, imágenes caducadas y lecturas fallidas. Solo guarda enteros de
nanosegundos y motivos: nunca píxeles, puntos corporales ni cajas.

Las marcas se reciben desde fuera (reloj inyectado por quien llama) para
poder probar los límites sin `sleep`. La latencia de software
(`received_ns` a `published_ns`) se mantiene separada del reloj causal de
evidencia (`event_ns`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from fallmonitor.contracts import FramePacket


class TelemetryError(ValueError):
    """Registro de telemetría incoherente o fuera de orden."""


@dataclass(frozen=True)
class FrameTiming:
    """Tiempos de un frame ya publicado (sin contenido de imagen)."""

    frame_id: int
    event_ns: int
    received_ns: int
    inference_start_ns: int
    inference_end_ns: int
    published_ns: int
    discarded_before: int = 0

    @property
    def processing_latency_ns(self) -> int:
        return self.published_ns - self.received_ns

    @property
    def inference_ns(self) -> int:
        return self.inference_end_ns - self.inference_start_ns

    @property
    def event_lag_ns(self) -> int:
        """Retraso de la evidencia respecto a su llegada al proceso."""
        return self.received_ns - self.event_ns


@dataclass(frozen=True)
class TelemetrySummary:
    frames_received: int
    frames_published: int
    incomplete_frames: int
    discarded_frames: int
    read_failures: int
    stale_frames: int
    p95_processing_latency_ns: int | None
    p95_inference_ns: int | None
    max_event_lag_ns: int | None


@dataclass
class _FrameEnCurso:
    event_ns: int
    received_ns: int
    discarded_before: int
    inference_start_ns: int | None = None
    inference_end_ns: int | None = None


def _percentil_95(valores: list[int]) -> int | None:
    """Percentil 95 por rango más cercano, sin interpolar."""
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = max(math.ceil(0.95 * len(ordenados)) - 1, 0)
    return ordenados[indice]


@dataclass
class Telemetry:
    """Acumulador en memoria de una sesión; no escribe en disco."""

    _en_curso: dict[int, _FrameEnCurso] = field(default_factory=dict)
    _registros: list[FrameTiming] = field(default_factory=list)
    _recibidos: int = 0
    _descartadas: int = 0
    _fallos_lectura: int = 0
    _caducadas: int = 0

    # -- registro --------------------------------------------------------

    def note_received(self, paquete: FramePacket) -> None:
        if paquete.frame_id in self._en_curso:
            raise TelemetryError(
                f"el frame {paquete.frame_id} ya estaba registrado"
            )
        if paquete.event_ns > paquete.received_ns:
            raise TelemetryError(
                f"frame {paquete.frame_id}: la evidencia ({paquete.event_ns}) "
                f"no puede ser posterior a su recepción ({paquete.received_ns})"
            )
        self._en_curso[paquete.frame_id] = _FrameEnCurso(
            event_ns=paquete.event_ns,
            received_ns=paquete.received_ns,
            discarded_before=self._descartadas,
        )
        self._recibidos += 1

    def _en_curso_o_fallo(self, frame_id: int) -> _FrameEnCurso:
        registro = self._en_curso.get(frame_id)
        if registro is None:
            raise TelemetryError(
                f"frame {frame_id} sin recepción previa; no se puede "
                "instrumentar su latencia"
            )
        return registro

    def note_inference_start(self, frame_id: int, start_ns: int) -> None:
        registro = self._en_curso_o_fallo(frame_id)
        if start_ns < registro.received_ns:
            raise TelemetryError(
                f"frame {frame_id}: el inicio de inferencia ({start_ns}) es "
                f"anterior a la recepción ({registro.received_ns})"
            )
        registro.inference_start_ns = start_ns

    def note_inference_end(self, frame_id: int, end_ns: int) -> None:
        registro = self._en_curso_o_fallo(frame_id)
        if registro.inference_start_ns is None:
            raise TelemetryError(
                f"frame {frame_id}: fin de inferencia sin inicio registrado"
            )
        if end_ns < registro.inference_start_ns:
            raise TelemetryError(
                f"frame {frame_id}: el fin de inferencia ({end_ns}) es "
                f"anterior a su inicio ({registro.inference_start_ns})"
            )
        registro.inference_end_ns = end_ns

    def note_published(self, frame_id: int, published_ns: int) -> None:
        registro = self._en_curso_o_fallo(frame_id)
        if registro.inference_start_ns is None or registro.inference_end_ns is None:
            raise TelemetryError(
                f"frame {frame_id}: publicación sin inferencia completa"
            )
        if published_ns < registro.inference_end_ns:
            raise TelemetryError(
                f"frame {frame_id}: la publicación ({published_ns}) es "
                f"anterior al fin de inferencia ({registro.inference_end_ns})"
            )

        self._registros.append(
            FrameTiming(
                frame_id=frame_id,
                event_ns=registro.event_ns,
                received_ns=registro.received_ns,
                inference_start_ns=registro.inference_start_ns,
                inference_end_ns=registro.inference_end_ns,
                published_ns=published_ns,
                discarded_before=registro.discarded_before,
            )
        )
        del self._en_curso[frame_id]

    def note_discarded(self, cantidad: int = 1) -> None:
        if cantidad < 0:
            raise TelemetryError("la cantidad descartada no puede ser negativa")
        self._descartadas += cantidad

    def note_read_failure(self, cantidad: int = 1) -> None:
        if cantidad < 0:
            raise TelemetryError("la cantidad de fallos no puede ser negativa")
        self._fallos_lectura += cantidad

    def note_stale_frame(self, cantidad: int = 1) -> None:
        if cantidad < 0:
            raise TelemetryError("la cantidad de caducadas no puede ser negativa")
        self._caducadas += cantidad

    # -- consulta --------------------------------------------------------

    def timings(self) -> tuple[FrameTiming, ...]:
        return tuple(self._registros)

    def summary(self) -> TelemetrySummary:
        return TelemetrySummary(
            frames_received=self._recibidos,
            frames_published=len(self._registros),
            incomplete_frames=len(self._en_curso),
            discarded_frames=self._descartadas,
            read_failures=self._fallos_lectura,
            stale_frames=self._caducadas,
            p95_processing_latency_ns=_percentil_95(
                [registro.processing_latency_ns for registro in self._registros]
            ),
            p95_inference_ns=_percentil_95(
                [registro.inference_ns for registro in self._registros]
            ),
            max_event_lag_ns=(
                max(registro.event_lag_ns for registro in self._registros)
                if self._registros
                else None
            ),
        )
