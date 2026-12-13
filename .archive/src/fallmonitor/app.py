"""Composición de la demo sintética con el temporizador real (F4a).

`demo` recorre una traza de estados (sin imágenes) y aplica el mismo
`FloorTimer` que usará la ejecución con cámara. No abre cámara, no carga
pesos y no necesita GPU ni red.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from fallmonitor.config import Timing
from fallmonitor.contracts import (
    FloorPersistenceEvent,
    FramePacket,
    Observation,
    State,
    Trace,
)
from fallmonitor.pose import PoseAdapter
from fallmonitor.reglas import (
    FloorTimer,
    GeometryEvaluator,
    TimerStatus,
    TimerUpdate,
)
from fallmonitor.reglas.configuracion import ShadowRuleSettings
from fallmonitor.reglas.motor_sombra import ShadowRuleEngine, ShadowRuleUpdate
from fallmonitor.reglas.resolucion_perfiles import PerfilResuelto, resolver_perfil
from fallmonitor.source import FrameSource, FrameStatus
from fallmonitor.telemetry import Telemetry, TelemetrySummary

# Espejo de `configs/demo_synthetic.json`, para que `demo` funcione también
# desde una instalación que no lleve el árbol de configuración al lado.
# `tests/test_app.py` comprueba que ambos coinciden.
DEFAULT_DEMO_TIMING = Timing(
    persistence_s=120.0,
    rearm_s=2.0,
    max_gap_s=0.2,
    target_decisions_per_s=8.0,
)


@dataclass(frozen=True)
class TraceRun:
    """Resultado de aplicar el temporizador a una traza de estados."""

    observations: int
    duration_ns: int
    counts_by_state: dict[str, int]
    alerts: tuple[FloorPersistenceEvent, ...]
    final_status: TimerStatus
    credited_ns: int
    max_credited_ns: int


def timer_from_timing(timing: Timing) -> FloorTimer:
    """Temporizador causal construido con la temporización del perfil."""
    return FloorTimer(
        persistence_s=timing.persistence_s,
        rearm_s=timing.rearm_s,
        max_gap_s=timing.max_gap_s,
    )


def run_trace(
    trace: Trace,
    timing: Timing | None = None,
    *,
    timer: FloorTimer | None = None,
) -> TraceRun:
    """Recorre la traza en orden y acumula estados con el temporizador real.

    Un temporizador ya creado puede reutilizarse (por ejemplo, para seguir
    alimentándolo después de la demo en una prueba de integración).
    """
    if timer is None:
        timer = timer_from_timing(timing or DEFAULT_DEMO_TIMING)

    alertas: list[FloorPersistenceEvent] = []
    ultima = None
    maximo_acreditado = 0
    for observacion in trace.observations:
        ultima = timer.update(observacion)
        maximo_acreditado = max(maximo_acreditado, ultima.credited_ns)
        if ultima.alert is not None:
            alertas.append(ultima.alert)

    return TraceRun(
        observations=len(trace.observations),
        duration_ns=trace.duration_ns,
        counts_by_state=trace.counts_by_state(),
        alerts=tuple(alertas),
        final_status=timer.status,
        credited_ns=ultima.credited_ns if ultima is not None else 0,
        max_credited_ns=maximo_acreditado,
    )


# -- cadena fuente -> pose -> geometría -> temporizador --------------------


@dataclass(frozen=True)
class PipelineUpdate:
    """Resultado de un ciclo de la cadena de ejecución."""

    status: FrameStatus
    observation: Observation
    timer: TimerUpdate
    packet: FramePacket | None
    shadow_rules: ShadowRuleUpdate | None = None


class Pipeline:
    """Compone captura, pose, geometría, temporizador y telemetría.

    Una lectura fallida o una imagen caducada no producen detección: se
    traducen a `UNKNOWN`, de modo que el temporizador no acredita el
    intervalo ni se fabrica pose. Solo se consume una imagen por ciclo; la
    fuente mantiene como máximo un hueco pendiente.
    """

    def __init__(
        self,
        *,
        source: FrameSource,
        pose: PoseAdapter,
        geometry: GeometryEvaluator,
        timer: FloorTimer,
        conf: float,
        imgsz: int,
        device: str,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        telemetry: Telemetry | None = None,
        session_id: str = "live",
        target_decisions_per_s: float | None = None,
        enable_shadow_rules: bool = False,
        shadow_rules_settings: ShadowRuleSettings | None = None,
        shadow_perfil: str | None = None,
    ) -> None:
        if target_decisions_per_s is not None and target_decisions_per_s <= 0:
            raise ValueError("target_decisions_per_s debe ser positivo")
        self.source = source
        self.pose = pose
        self.geometry = geometry
        self.timer = timer
        self.telemetry = telemetry or Telemetry()
        self._conf = conf
        self._imgsz = imgsz
        self._device = device
        self._clock_ns = clock_ns
        self._session_id = session_id
        # Resolución explícita (C1): sin settings inyectados se resuelve el
        # perfil declarado de esta superficie; por defecto son los defaults
        # de código, exactamente como antes, pero ahora con procedencia.
        self._perfil_resuelto: PerfilResuelto | None = None
        self._shadow_rules = None
        if enable_shadow_rules:
            if shadow_rules_settings is not None:
                self._perfil_resuelto = PerfilResuelto(
                    shadow_rules_settings, "app", "inyectado-explicitamente")
            else:
                self._perfil_resuelto = resolver_perfil("app", shadow_perfil)
            self._shadow_rules = ShadowRuleEngine(settings=self._perfil_resuelto.settings)
        self._source_generation = getattr(source, "generation", None)
        self._descartes_vistos = source.discarded_frames
        self._ultima_clave = "sin-asociacion"
        # Cadencia de decisiones. Con 0 no se limita y `step_if_due` se
        # comporta como `step`.
        self._periodo_decision_ns = (
            0
            if target_decisions_per_s is None
            else int(1e9 / target_decisions_per_s)
        )
        # `0` deja pasar el primer turno. Cada turno concedido reancla el
        # siguiente al instante actual, nunca al turno perdido: así un
        # retraso no se recupera con una ráfaga.
        self._proximo_turno_ns = 0

    @property
    def perfil_resuelto(self) -> PerfilResuelto | None:
        """Procedencia del perfil de reglas en uso (None si está apagado)."""
        return self._perfil_resuelto

    def close(self) -> None:
        """Libera la fuente; idempotente."""
        if self._shadow_rules is not None:
            self._shadow_rules.reset()
        self.source.close()

    def seconds_until_due(self) -> float:
        """Espera activa hasta el próximo turno de decisión, en segundos."""
        if self._periodo_decision_ns == 0:
            return 0.0
        restante_ns = self._proximo_turno_ns - int(self._clock_ns())
        return max(restante_ns, 0) / 1e9

    def step_if_due(self) -> PipelineUpdate | None:
        """Un ciclo solo si la cadencia configurada lo permite.

        Devuelve `None` cuando el limitador omite el turno. Un turno omitido
        no toca la fuente: no es una lectura fallida y no deja evidencia.
        """
        ahora_ns = int(self._clock_ns())
        if self._periodo_decision_ns and ahora_ns < self._proximo_turno_ns:
            return None
        if self._periodo_decision_ns:
            self._proximo_turno_ns = ahora_ns + self._periodo_decision_ns
        return self.step()

    def step(self) -> PipelineUpdate:
        self.source.poll()
        lectura = self.source.next_frame()
        source_generation = getattr(self.source, "generation", None)
        if source_generation != self._source_generation:
            self._source_generation = source_generation
            if self._shadow_rules is not None:
                self._shadow_rules.reset()

        nuevos_descartes = self.source.discarded_frames - self._descartes_vistos
        if nuevos_descartes > 0:
            self.telemetry.note_discarded(nuevos_descartes)
            self._descartes_vistos = self.source.discarded_frames

        if lectura.status is not FrameStatus.OK:
            if lectura.status in (FrameStatus.READ_FAILED, FrameStatus.NO_FRAME):
                # Un poll fallido no deja imagen pendiente: el siguiente
                # `next_frame` informa NO_FRAME con el motivo del fallo.
                self.telemetry.note_read_failure()
            elif lectura.status is FrameStatus.STALE:
                self.telemetry.note_stale_frame()
            observacion = Observation(
                event_ns=int(self._clock_ns()),
                session_id=self._session_id,
                episode_key=self._ultima_clave,
                state=State.UNKNOWN,
                reason=lectura.reason or lectura.status.value,
            )
            actualizacion = self.timer.update(observacion)
            shadow = (
                self._shadow_rules.interrupt(
                    lectura.reason or lectura.status.value
                )
                if self._shadow_rules is not None
                else None
            )
            return PipelineUpdate(
                lectura.status,
                observacion,
                actualizacion,
                None,
                shadow,
            )

        paquete = lectura.packet
        if paquete is None:  # defensa: OK siempre entrega paquete
            raise RuntimeError("la fuente devolvió OK sin paquete")

        self.telemetry.note_received(paquete)
        inicio_ns = int(self._clock_ns())
        detecciones = self.pose.detect(
            paquete, conf=self._conf, imgsz=self._imgsz, device=self._device
        )
        fin_ns = int(self._clock_ns())
        self.telemetry.note_inference_start(paquete.frame_id, inicio_ns)
        self.telemetry.note_inference_end(paquete.frame_id, fin_ns)

        observacion = self.geometry.observe(
            event_ns=paquete.event_ns,
            session_id=self._session_id,
            detections=detecciones,
        )
        self._ultima_clave = observacion.episode_key
        actualizacion = self.timer.update(observacion)
        self.telemetry.note_published(paquete.frame_id, int(self._clock_ns()))
        shadow = (
            self._shadow_rules.update(
                detecciones,
                event_ns=paquete.event_ns,
                session_id=self._session_id,
            )
            if self._shadow_rules is not None
            else None
        )
        return PipelineUpdate(
            FrameStatus.OK,
            observacion,
            actualizacion,
            paquete,
            shadow,
        )


# -- sesión de cámara y banco de prueba ------------------------------------


def run_camera(
    pipeline: Pipeline,
    *,
    max_steps: int | None = None,
    on_update: Callable[[PipelineUpdate], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Modo sombra: consume frames hasta que el operador lo detiene.

    Respeta la cadencia del pipeline: cuando el limitador omite un turno se
    espera al siguiente en vez de girar en vacío. `max_steps` cuenta ciclos
    procesados, no turnos omitidos. Siempre cierra la fuente, también si el
    bucle se interrumpe. No guarda imágenes ni metadatos.
    """
    pasos = 0
    try:
        while max_steps is None or pasos < max_steps:
            actualizacion = pipeline.step_if_due()
            if actualizacion is None:
                pausa_s = pipeline.seconds_until_due()
                if pausa_s > 0:
                    sleep(pausa_s)
                continue
            pasos += 1
            if on_update is not None:
                on_update(actualizacion)
    finally:
        pipeline.close()
    return pasos


@dataclass(frozen=True)
class BenchReport:
    decisions: int
    elapsed_ns: int
    decisions_per_s: float
    discarded_frames: int
    read_failures: int
    stale_frames: int
    p95_processing_latency_ns: int | None
    p95_inference_ns: int | None
    simulated: bool


def run_bench(
    pipeline: Pipeline,
    *,
    duration_ns: int,
    clock_ns: Callable[[], int] = time.monotonic_ns,
    simulated: bool = False,
    max_steps: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> BenchReport:
    """Mide cadencia útil, descartes y latencia p95 durante un periodo.

    Aplica la misma cadencia que `run_camera`: los turnos omitidos no se
    cuentan como decisiones ni como lecturas fallidas. `simulated=True`
    solo se usa con dobles de prueba: el informe debe etiquetarse como
    simulado y no presentarse como rendimiento real.
    """
    inicio_ns = int(clock_ns())
    decisiones = 0
    pasos = 0
    try:
        while True:
            actualizacion = pipeline.step_if_due()
            if actualizacion is None:
                pausa_s = pipeline.seconds_until_due()
                if pausa_s > 0:
                    sleep(pausa_s)
                continue
            pasos += 1
            if actualizacion.status is FrameStatus.OK:
                decisiones += 1
            ahora_ns = int(clock_ns())
            if ahora_ns - inicio_ns >= duration_ns:
                break
            if max_steps is not None and pasos >= max_steps:
                break
    finally:
        pipeline.close()

    resumen: TelemetrySummary = pipeline.telemetry.summary()
    transcurrido_ns = max(int(clock_ns()) - inicio_ns, 1)
    return BenchReport(
        decisions=decisiones,
        elapsed_ns=transcurrido_ns,
        decisions_per_s=decisiones / (transcurrido_ns / 1e9),
        discarded_frames=resumen.discarded_frames,
        read_failures=resumen.read_failures,
        stale_frames=resumen.stale_frames,
        p95_processing_latency_ns=resumen.p95_processing_latency_ns,
        p95_inference_ns=resumen.p95_inference_ns,
        simulated=simulated,
    )


def _ms(valor_ns: int | None) -> str:
    return "sin datos" if valor_ns is None else f"{valor_ns / 1e6:.1f} ms"


def format_bench_report(
    report: BenchReport,
    *,
    profile_id: str,
    weights_sha256: str,
) -> tuple[str, ...]:
    """Líneas del informe, con la naturaleza de la medición explícita."""
    lineas: list[str] = []
    if report.simulated:
        lineas.append(
            "AVISO: medición SIMULADA con dobles; no es rendimiento real."
        )
    lineas.extend(
        [
            f"Bench: perfil {profile_id}, pesos {weights_sha256[:12]}...",
            f"  decisiones procesadas: {report.decisions}",
            f"  duración observada: {report.elapsed_ns / 1e9:.3f} s",
            f"  cadencia útil: {report.decisions_per_s:.2f} decisiones/s",
            f"  descartes de captura: {report.discarded_frames}",
            f"  lecturas fallidas: {report.read_failures}",
            f"  imágenes caducadas: {report.stale_frames}",
            "  p95 recepción->publicación: "
            + _ms(report.p95_processing_latency_ns),
            f"  p95 inferencia: {_ms(report.p95_inference_ns)}",
            (
                "  medición local de software: no incluye latencia "
                "cámara-pantalla ni acredita recall."
            ),
        ]
    )
    return tuple(lineas)
