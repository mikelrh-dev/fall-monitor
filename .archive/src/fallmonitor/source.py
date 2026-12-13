"""Fuente de captura con una sola imagen pendiente (S2).

El backend entrega imágenes; esta capa las fecha, sustituye la pendiente
por la más reciente y marca lectura fallida, imagen caducada o ausencia de
imagen. No interpreta el contenido y nunca guarda píxeles en disco.

OpenCV se importa de forma perezosa dentro de `OpenCvBackend`, de modo que
el paquete y sus pruebas funcionan sin él (fase 1 y dobles de cámara).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

from fallmonitor.contracts import FramePacket


class SourceError(RuntimeError):
    """No se pudo abrir, leer o reiniciar la fuente de captura."""


class FrameStatus(str, Enum):
    OK = "OK"
    NO_FRAME = "NO_FRAME"
    STALE = "STALE"
    READ_FAILED = "READ_FAILED"


@dataclass(frozen=True)
class CapturedImage:
    """Imagen del backend con una marca de fuente solo si es fiable.

    `event_ns` es opcional: una cámara no aporta habitualmente un reloj de
    captura fiable, mientras que un replay sí puede aportar el tiempo del
    vídeo. Si se declara la marca, hay que declarar su procedencia.
    """

    image: object
    event_ns: int | None = None
    source_time_origin: str | None = None

    def __post_init__(self) -> None:
        if self.event_ns is not None:
            if self.event_ns < 0:
                raise SourceError("event_ns de la fuente no puede ser negativo")
            if not self.source_time_origin:
                raise SourceError(
                    "una marca de fuente exige declarar su procedencia "
                    "(source_time_origin)"
                )


class CaptureBackend(Protocol):
    """Interfaz mínima que debe cumplir una captura (cámara o replay)."""

    def read(self) -> CapturedImage | None:
        """Devuelve una imagen nueva, o None si la lectura falla."""

    def close(self) -> None:
        """Libera el recurso de captura."""


class OpenCvBackend:
    """Backend real de OpenCV. No se instancia en las pruebas de F2."""

    def __init__(
        self,
        fuente: int | str,
        *,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        if isinstance(fuente, str) and not fuente.strip():
            raise SourceError("la URL de cámara no puede estar vacía")

        import cv2  # importación perezosa: el paquete no depende de OpenCV

        self._captura = cv2.VideoCapture(fuente)
        if not self._captura.isOpened():
            self._captura.release()
            # No se repite la fuente en el error: una URL puede contener
            # credenciales y no debe acabar en la consola ni en un informe.
            raise SourceError("no se pudo abrir la fuente de cámara")
        # La resolución solicitada es orientativa: el backend puede ajustarla.
        if width is not None:
            self._captura.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            self._captura.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Resolución efectiva que declara el backend tras aplicar la petición.
        self._frame_size = (
            int(round(self._captura.get(cv2.CAP_PROP_FRAME_WIDTH))),
            int(round(self._captura.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        )

    @property
    def frame_size(self) -> tuple[int, int]:
        """Ancho y alto efectivos de la captura, tal como los declara OpenCV."""
        return self._frame_size

    def read(self) -> CapturedImage | None:
        leida, imagen = self._captura.read()
        if not leida or imagen is None:
            return None
        # OpenCV no garantiza un reloj de captura por frame; no se inventa.
        return CapturedImage(image=imagen)

    def close(self) -> None:
        self._captura.release()


@dataclass(frozen=True)
class SourceRead:
    """Resultado de consumir el hueco de imagen."""

    status: FrameStatus
    packet: FramePacket | None = None
    reason: str | None = None


class FrameSource:
    """Lee de un backend y mantiene como máximo una imagen pendiente.

    El reloj se inyecta para poder probar los límites sin `sleep`. El backend
    se abre de nuevo solo con `restart()`, que es explícito: un reinicio
    incrementa `generation` y vacía la imagen pendiente, de modo que quien
    consume pueda invalidar la continuidad.
    """

    def __init__(
        self,
        abrir_backend: Callable[[], CaptureBackend],
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        max_frame_age_ns: int,
        session_id: str = "live",
    ) -> None:
        if max_frame_age_ns <= 0:
            raise SourceError("max_frame_age_ns debe ser positivo")
        self._abrir_backend = abrir_backend
        self._clock_ns = clock_ns
        self._max_frame_age_ns = int(max_frame_age_ns)
        self.session_id = session_id

        self._backend: CaptureBackend | None = None
        self._pendiente: CapturedImage | None = None
        self._pendiente_received_ns = 0
        self._frame_id = 0
        self._generation = 1
        self._ultimo_reloj_ns = -1
        self._motivo: str | None = None

        self.discarded_frames = 0
        self.stale_frames = 0
        self.read_failures = 0
        self._abrir()

    # -- estado ---------------------------------------------------------

    @property
    def is_open(self) -> bool:
        return self._backend is not None

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def last_reason(self) -> str | None:
        return self._motivo

    # -- ciclo de vida ---------------------------------------------------

    def _abrir(self) -> None:
        try:
            backend = self._abrir_backend()
        except Exception as error:  # también SourceError del backend
            self._backend = None
            self._motivo = f"no se pudo abrir la fuente: {error}"
            return

        self._backend = backend

    def close(self) -> None:
        if self._backend is not None:
            self._backend.close()
            self._backend = None
        self._pendiente = None

    def restart(self) -> None:
        """Cierre y apertura explícitos; invalida la imagen pendiente."""
        self.close()
        self._generation += 1
        self._abrir()

    # -- lectura ---------------------------------------------------------

    def _ahora(self) -> int | None:
        ahora = int(self._clock_ns())
        if ahora < self._ultimo_reloj_ns:
            self._motivo = "reloj no monotónico en la fuente"
            return None
        self._ultimo_reloj_ns = ahora
        return ahora

    def poll(self) -> FrameStatus:
        """Trae como mucho una imagen. La pendiente anterior se descarta."""
        if self._backend is None:
            self._motivo = "fuente cerrada o no disponible"
            self.read_failures += 1
            return FrameStatus.READ_FAILED

        try:
            capturada = self._backend.read()
        except Exception as error:
            self.read_failures += 1
            self._motivo = f"lectura fallida: {error}"
            return FrameStatus.READ_FAILED

        if capturada is None:
            self.read_failures += 1
            self._motivo = "lectura fallida: el backend no devolvió imagen"
            return FrameStatus.READ_FAILED

        # La recepción se fecha después de `read()`: mide cuándo tiene la
        # aplicación la imagen, no cuándo la capturó el sensor (eso es
        # `event_ns`, y solo existe si la fuente lo declara).
        ahora = self._ahora()
        if ahora is None:
            self.read_failures += 1
            return FrameStatus.READ_FAILED

        if capturada.event_ns is not None and capturada.event_ns > ahora:
            self.read_failures += 1
            self._motivo = (
                "reloj de fuente por delante de la recepción: "
                f"{capturada.event_ns} > {ahora}"
            )
            return FrameStatus.READ_FAILED

        if self._pendiente is not None:
            # Una sola imagen pendiente: se sustituye por la más reciente.
            self.discarded_frames += 1
        self._pendiente = capturada
        self._pendiente_received_ns = ahora
        self._motivo = None
        return FrameStatus.OK

    def next_frame(self) -> SourceRead:
        """Consume la pendiente si existe y no ha caducado."""
        if self._pendiente is None:
            return SourceRead(FrameStatus.NO_FRAME, None, self._motivo)

        ahora = self._ahora()
        if ahora is None:
            return SourceRead(FrameStatus.READ_FAILED, None, self._motivo)

        edad_ns = ahora - self._pendiente_received_ns
        if edad_ns > self._max_frame_age_ns:
            self._pendiente = None
            self.stale_frames += 1
            self._motivo = f"imagen caducada: {edad_ns} ns desde la recepción"
            return SourceRead(FrameStatus.STALE, None, self._motivo)

        capturada = self._pendiente
        self._pendiente = None
        event_ns = (
            capturada.event_ns
            if capturada.event_ns is not None
            else self._pendiente_received_ns
        )
        paquete = FramePacket(
            frame_id=self._frame_id,
            event_ns=event_ns,
            received_ns=self._pendiente_received_ns,
            image=capturada.image,
            source_time_ns=capturada.event_ns,
            source_time_origin=capturada.source_time_origin,
        )
        self._frame_id += 1
        return SourceRead(FrameStatus.OK, paquete, None)
