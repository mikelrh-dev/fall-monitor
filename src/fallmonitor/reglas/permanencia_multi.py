"""Permanencia en suelo independiente por track (compatibilidad multi-track).

Cada identificador del seguimiento multi-track existente dispone de su
propio par `GeometryEvaluator` + `FloorTimer`, con la lógica interna actual
intacta: la observación de cada track se clasifica solo desde su detección
con los mismos criterios geométricos, y el tiempo solo se acredita con
observaciones `FLOOR` de ese track. La aparición o desaparición de otras
personas no toca el contexto de un track; un track ausente en un fotograma
recibe una observación `UNKNOWN` de ausencia (nunca se abona ese intervalo;
la acumulación previa se conserva solo dentro de `max_gap`). Si un track
alertado pierde su asociación (`BLOCKED`) y después se observa erguido de
forma válida, su temporizador se sustituye por uno nuevo a cero: no se
transfiere acreditación y un ID distinto nunca hereda el contador de otro.

El camino single-track (`GeometryEvaluator` + `FloorTimer` a secas) no
cambia: este gestor es aditivo y lo usan los visores cuando el motor sombra
produce tracks. La detección de caídas no influye en la permanencia: una
persona puede acumular permanencia sin que nunca se haya observado una caída.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

from fallmonitor.contracts import Detection, Observation, State
from fallmonitor.reglas.permanencia import FloorTimer, TimerStatus, TimerUpdate
from fallmonitor.reglas.postura import GeometryCriteria, GeometryEvaluator


@dataclass(frozen=True)
class ResultadoPermanenciaTrack:
    """Observación geométrica y actualización del temporizador de un track."""

    track_id: int
    observacion: Observation
    actualizacion: TimerUpdate


@dataclass
class _ContextoTrack:
    evaluador: GeometryEvaluator
    temporizador: FloorTimer
    ultima_vez_ns: int


def _normalizar_entradas(tracks) -> dict[int, Detection]:
    """Acepta mapping id→detección, TrackRuleUpdate o tuplas (id, detección)."""
    if isinstance(tracks, Mapping):
        return {int(track_id): deteccion for track_id, deteccion in tracks.items()}
    normalizadas: dict[int, Detection] = {}
    for elemento in tracks:
        track_id = getattr(elemento, "track_id", None)
        deteccion = getattr(elemento, "detection", None)
        if track_id is None or deteccion is None:
            track_id, deteccion = elemento  # tupla (track_id, Detection)
        normalizadas[int(track_id)] = deteccion
    return normalizadas


class PermanenciaMultiTrack:
    """Un `FloorTimer` por identificador de track, cajones independientes."""

    def __init__(
        self,
        criterios: GeometryCriteria,
        *,
        persistence_s: float,
        rearm_s: float,
        max_gap_s: float,
        tolerar_huecos: bool = False,
        conservar_ausencia_s: float | None = None,
        fabrica_evaluador: Callable[[GeometryCriteria], GeometryEvaluator] = GeometryEvaluator,
    ) -> None:
        self._criterios = criterios
        self._fabrica_evaluador = fabrica_evaluador
        self._persistence_s = float(persistence_s)
        self._rearm_s = float(rearm_s)
        self._max_gap_s = float(max_gap_s)
        self._tolerar_huecos = bool(tolerar_huecos)
        horizonte = conservar_ausencia_s
        if horizonte is None:
            horizonte = max(2.0 * self._max_gap_s, self._persistence_s)
        self._conservar_ausencia_ns = int(round(float(horizonte) * 1e9))
        self._contextos: dict[int, _ContextoTrack] = {}

    def reiniciar(self) -> None:
        """Descarta todos los contextos (nueva sesión o nueva vuelta)."""
        self._contextos.clear()

    # Alias en el estilo del resto de componentes del proyecto.
    reset = reiniciar

    def _nuevo_temporizador(self) -> FloorTimer:
        return FloorTimer(
            persistence_s=self._persistence_s,
            rearm_s=self._rearm_s,
            max_gap_s=self._max_gap_s,
            tolerar_huecos=self._tolerar_huecos,
        )

    def _contexto(self, track_id: int, event_ns: int) -> _ContextoTrack:
        contexto = self._contextos.get(track_id)
        if contexto is None:
            contexto = _ContextoTrack(
                evaluador=self._fabrica_evaluador(self._criterios),
                temporizador=self._nuevo_temporizador(),
                ultima_vez_ns=event_ns,
            )
            self._contextos[track_id] = contexto
        return contexto

    def actualizar(
        self,
        tracks: Iterable[Any] | Mapping[int, Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> dict[int, ResultadoPermanenciaTrack]:
        """Actualiza la permanencia de los tracks presentes en este fotograma.

        Los tracks conocidos que no aparecen reciben una observación
        `UNKNOWN` de ausencia con la misma marca temporal; nunca se les
        abona ese intervalo. Devuelve el resultado por track (presentes y
        ausentes aún conservados).
        """
        presentes = _normalizar_entradas(tracks)
        resultados: dict[int, ResultadoPermanenciaTrack] = {}

        for track_id, deteccion in presentes.items():
            contexto = self._contexto(track_id, event_ns)
            observacion = contexto.evaluador.observe(
                event_ns=event_ns,
                session_id=session_id,
                detections=(deteccion,),
            )
            observacion = replace(
                observacion,
                episode_key=f"track-{track_id}-{observacion.episode_key}",
            )
            contexto.ultima_vez_ns = event_ns
            actualizacion = contexto.temporizador.update(observacion)
            resultados[track_id] = ResultadoPermanenciaTrack(
                track_id=track_id,
                observacion=observacion,
                actualizacion=actualizacion,
            )
            if (
                actualizacion.status is TimerStatus.BLOCKED
                and observacion.state is State.CLEAR_UPRIGHT
            ):
                # Recuperación válida tras el bloqueo: el temporizador de
                # este track se sustituye por uno a cero (sin transferir
                # nada). El aviso de este fotograma sigue siendo el
                # BLOCKED ya emitido; el siguiente parte de cero.
                contexto.temporizador = self._nuevo_temporizador()

        for track_id, contexto in list(self._contextos.items()):
            if track_id in presentes:
                continue
            if event_ns - contexto.ultima_vez_ns > self._conservar_ausencia_ns:
                # El tracker ya no puede devolver este identificador (caducó
                # su asociación): su contexto no se reutiliza jamás.
                del self._contextos[track_id]
                continue
            observacion = contexto.evaluador.observe(
                event_ns=event_ns,
                session_id=session_id,
                detections=(),
            )
            observacion = replace(
                observacion,
                episode_key=f"track-{track_id}-{observacion.episode_key}",
            )
            resultados[track_id] = ResultadoPermanenciaTrack(
                track_id=track_id,
                observacion=observacion,
                actualizacion=contexto.temporizador.update(observacion),
            )
        return resultados

    def ids_activos(self) -> tuple[int, ...]:
        return tuple(sorted(self._contextos))
