"""Temporizador causal de permanencia en suelo (S4).

Sin OpenCV, GPU ni reloj global: solo recibe `Observation` ya interpretadas
y marcas enteras de nanosegundos. Acumula únicamente intervalos entre
observaciones `FLOOR` consecutivas de la misma asociación, no abona tiempo
no observado y emite como máximo un aviso por episodio.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from fallmonitor.contracts import FloorPersistenceEvent, Observation, State


class TimerError(ValueError):
    """Parámetros del temporizador fuera de rango."""


class TimerStatus(str, Enum):
    """Estados del temporizador de permanencia."""
    IDLE = "IDLE"
    ACCUMULATING = "ACCUMULATING"
    ALERTED = "ALERTED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True)
class TimerUpdate:
    """Resultado de actualizar el temporizador: estado y aviso si toca."""
    status: TimerStatus
    alerted: bool
    credited_ns: int
    rearm_credited_ns: int
    alert: FloorPersistenceEvent | None = None
    reason: str | None = None


class FloorTimer:
    """Acumulación causal, aviso único y rearme ligado a la asociación.

    Las marcas repetidas o anteriores se rechazan sin generar evidencia y
    sin modificar el estado. Un cambio de sesión reinicia todo: la
    continuidad no se hereda entre sesiones ni tras un reinicio de cámara.
    """

    def __init__(
        self,
        *,
        persistence_s: float,
        rearm_s: float,
        max_gap_s: float,
        tolerar_huecos: bool = False,
    ) -> None:
        self._persistence_ns = int(round(persistence_s * 1e9))
        self._rearm_ns = int(round(rearm_s * 1e9))
        self._max_gap_ns = int(round(max_gap_s * 1e9))
        # Solo para la demo en directo con confirmación del operador. Por
        # defecto se mantiene el criterio estricto del runtime evaluado.
        self._tolerar_huecos = bool(tolerar_huecos)
        if self._persistence_ns <= 0:
            raise TimerError("persistence_s debe ser positivo")
        if self._rearm_ns < 0:
            raise TimerError("rearm_s no puede ser negativo")
        if self._max_gap_ns <= 0:
            raise TimerError("max_gap_s debe ser positivo")

        self._session_id: str | None = None
        self._last_event_ns: int | None = None
        self._last_state: State | None = None
        self._episode_key: str | None = None
        self._credited_ns = 0
        self._last_floor_event_ns: int | None = None

        self._alerted = False
        self._alerted_episode_key: str | None = None
        self._rearm_credited_ns = 0
        self._last_clear_event_ns: int | None = None
        self._blocked = False

    # -- estado ----------------------------------------------------------

    @property
    def status(self) -> TimerStatus:
        """Estado actual del temporizador."""
        if self._blocked:
            return TimerStatus.BLOCKED
        if self._alerted:
            return TimerStatus.ALERTED
        return TimerStatus.ACCUMULATING if self._episode_key else TimerStatus.IDLE

    def reset(self, motivo: str | None = None) -> TimerUpdate:
        """Finaliza la sesión: desbloquea y descarta toda acumulación."""
        self._session_id = None
        self._last_event_ns = None
        self._last_state = None
        self._episode_key = None
        self._credited_ns = 0
        self._last_floor_event_ns = None
        self._alerted = False
        self._alerted_episode_key = None
        self._rearm_credited_ns = 0
        self._last_clear_event_ns = None
        self._blocked = False
        return self._update(None, motivo or "sesión reiniciada por el operador")

    def _update(
        self, alert: FloorPersistenceEvent | None, reason: str | None = None
    ) -> TimerUpdate:
        return TimerUpdate(
            status=self.status,
            alerted=self._alerted,
            credited_ns=self._credited_ns,
            rearm_credited_ns=self._rearm_credited_ns,
            alert=alert,
            reason=reason,
        )

    def _reset_episode(self) -> None:
        self._episode_key = None
        self._credited_ns = 0
        self._last_floor_event_ns = None

    # -- actualización ---------------------------------------------------

    def update(self, observation: Observation) -> TimerUpdate:
        """Actualiza el temporizador con una observación nueva."""
        if self._session_id is not None and observation.session_id != self._session_id:
            self.reset(f"sesión nueva: {observation.session_id}")
            self._session_id = observation.session_id
            return self._update(None, f"sesión nueva: {observation.session_id}")
        if self._session_id is None:
            self._session_id = observation.session_id

        if (
            self._last_event_ns is not None
            and observation.event_ns <= self._last_event_ns
        ):
            return self._update(None, "marca repetida o anterior")
        self._last_event_ns = observation.event_ns

        if observation.state is State.UNKNOWN:
            return self._on_unknown(observation)
        if observation.state is State.FLOOR:
            return self._on_floor(observation)
        return self._on_clear(observation)

    def _on_unknown(self, observation: Observation) -> TimerUpdate:
        if self._blocked:
            return self._update(None, "bloqueado tras perder la asociación")

        if self._alerted:
            if observation.episode_key != self._alerted_episode_key:
                # La asociación avisada no se puede recuperar: ni rearme ni
                # un segundo aviso en esta sesión.
                self._blocked = True
                self._last_state = State.UNKNOWN
                return self._update(None, "asociación perdida tras el aviso")
            # La incertidumbre no rearma ni interrumpe el aviso emitido.
            self._rearm_credited_ns = 0
            self._last_clear_event_ns = None
            self._last_state = State.UNKNOWN
            return self._update(None, "sin rearme por incertidumbre")

        if self._episode_key is None:
            return self._update(None, "sin episodio")

        if observation.episode_key != self._episode_key:
            # Varias detecciones u otra clave: evidencia de cambio de
            # objetivo, no un hueco breve de la misma persona.
            self._reset_episode()
            self._last_state = State.UNKNOWN
            return self._update(None, "asociación perdida: acumulación descartada")

        if (
            self._last_floor_event_ns is not None
            and observation.event_ns - self._last_floor_event_ns > self._max_gap_ns
        ):
            self._reset_episode()
            self._last_state = State.UNKNOWN
            return self._update(None, "hueco mayor que max_gap: acumulación reiniciada")

        # La siguiente FLOOR no debe abonar este intervalo no observado.
        self._last_state = State.UNKNOWN
        return self._update(None, "observación incierta breve")

    def _on_clear(self, observation: Observation) -> TimerUpdate:
        if self._blocked:
            return self._update(None, "bloqueado tras perder la asociación")

        if not self._alerted:
            if (
                self._tolerar_huecos
                and observation.state is State.CLEAR_OTHER
                and self._episode_key is not None
                and self._last_floor_event_ns is not None
                and observation.event_ns - self._last_floor_event_ns
                <= self._max_gap_ns
            ):
                # Duda breve sobre la misma persona: no se descarta lo
                # acumulado, pero el hueco tampoco se abona al volver a FLOOR
                # (nunca se acredita tiempo sin una observación FLOOR válida
                # que lo delimite por ambos lados de forma continua).
                self._last_state = observation.state
                return self._update(None, "postura no concluyente breve")
            self._reset_episode()
            self._last_state = observation.state
            self._last_clear_event_ns = observation.event_ns
            return self._update(None, "postura no en suelo")

        if observation.state is not State.CLEAR_UPRIGHT:
            # S3.1/S4: CLEAR_OTHER no acredita postura erguida ni rearma.
            self._rearm_credited_ns = 0
            self._last_clear_event_ns = None
            self._last_state = observation.state
            return self._update(None, "postura no erguida: sin rearme")

        if observation.episode_key != self._alerted_episode_key:
            # No se puede recuperar la asociación original: se bloquea la
            # sesión, nunca habrá un segundo aviso automático.
            self._blocked = True
            return self._update(None, "asociación perdida tras el aviso")

        if (
            self._last_state is State.CLEAR_UPRIGHT
            and self._last_clear_event_ns is not None
        ):
            delta = observation.event_ns - self._last_clear_event_ns
            if 0 < delta <= self._max_gap_ns:
                self._rearm_credited_ns += delta
            else:
                self._rearm_credited_ns = 0
        self._last_clear_event_ns = observation.event_ns
        self._last_state = State.CLEAR_UPRIGHT

        if self._rearm_credited_ns >= self._rearm_ns:
            self._alerted = False
            self._alerted_episode_key = None
            self._rearm_credited_ns = 0
            self._last_clear_event_ns = None
            self._reset_episode()
            return self._update(None, "rearmado tras postura erguida sostenida")

        return self._update(None, "rearme en curso")

    def _on_floor(self, observation: Observation) -> TimerUpdate:
        if self._blocked:
            return self._update(None, "bloqueado tras perder la asociación")

        if self._alerted:
            # El aviso sigue emitido; un cambio de caja no rearma y, si la
            # asociación no se puede recuperar, la sesión queda bloqueada.
            if observation.episode_key != self._alerted_episode_key:
                self._blocked = True
                return self._update(None, "asociación perdida tras el aviso")
            return self._update(None, "aviso ya emitido")

        if self._episode_key != observation.episode_key:
            self._episode_key = observation.episode_key
            self._credited_ns = 0
            self._last_floor_event_ns = observation.event_ns
            self._last_state = State.FLOOR
            return self._update(None, "episodio nuevo con cero tiempo acreditado")

        if self._last_state is State.FLOOR and self._last_floor_event_ns is not None:
            delta = observation.event_ns - self._last_floor_event_ns
            if delta <= 0:
                return self._update(None, "marca repetida o anterior")
            if delta <= self._max_gap_ns:
                self._credited_ns += delta
            else:
                # S4.5: a 8 Hz un tick perdido da 250 ms; el perfil base
                # reinicia la acumulación en ese caso.
                self._credited_ns = 0
                self._last_floor_event_ns = observation.event_ns
                self._last_state = State.FLOOR
                return self._update(
                    None, "hueco mayor que max_gap: acumulación reiniciada"
                )
        else:
            # Vuelta tras UNKNOWN o una duda tolerada: el hueco se mide desde
            # la última FLOOR válida, no desde la observación intermedia. Si
            # supera el límite se reinicia y se empieza a acumular desde esta
            # observación.
            if self._last_floor_event_ns is not None:
                hueco = observation.event_ns - self._last_floor_event_ns
                if hueco > self._max_gap_ns:
                    self._credited_ns = 0
                    self._last_floor_event_ns = observation.event_ns
                    self._last_state = State.FLOOR
                    return self._update(
                        None, "hueco mayor que max_gap: acumulación reiniciada"
                    )
                # Con tolerancia el episodio se conserva, pero el hueco no
                # se abona: solo cuentan intervalos entre observaciones
                # FLOOR consecutivas (la rama de arriba). El tiempo de la
                # duda/ausencia breve nunca suma al acreditado.

        self._last_floor_event_ns = observation.event_ns
        self._last_state = State.FLOOR

        if self._credited_ns >= self._persistence_ns:
            self._alerted = True
            self._alerted_episode_key = observation.episode_key
            self._rearm_credited_ns = 0
            self._last_clear_event_ns = None
            evento = FloorPersistenceEvent(
                event_ns=observation.event_ns,
                session_id=observation.session_id,
                episode_key=observation.episode_key,
            )
            return self._update(evento, "permanencia en suelo alcanzada")

        return self._update(None)
