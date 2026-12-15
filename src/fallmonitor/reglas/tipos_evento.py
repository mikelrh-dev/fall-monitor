"""Tipos de evento y de actualización por track usados por las reglas.

Reúne el vocabulario que comparten el motor y sus consumidores: estado de
una caída, evento confirmado, actualización por track y traza del candidato
para diagnóstico. No depende de ningún motor concreto; solo de los
contratos de datos y de los tipos de postura y seguimiento.
"""

from dataclasses import dataclass
from enum import Enum

from fallmonitor.contracts import Detection
from fallmonitor.reglas.clasificador_postura import PostureResult
from fallmonitor.reglas.seguimiento_postura import (
    StabilizedPosture,
    TrackingResult,
)


class FallStatus(str, Enum):
    """Estados posibles de una candidatura de caída."""
    NORMAL = "NORMAL"
    CANDIDATE = "CANDIDATE"
    CONFIRMED = "CONFIRMED"


@dataclass(frozen=True)
class FallEvent:
    """Tiempo de evento confirmado e inicio aproximado desde la muestra observada previa."""

    event_ns: int
    onset_estimate_ns: int
    session_id: str


@dataclass(frozen=True)
class CandidateTrace:
    """Instantánea aditiva de un candidato de caída, capturada solo para diagnóstico.

    Se construye desde valores ya calculados por el detector en sus puntos de retorno
    existentes; nunca realimenta ninguna decisión. Punto ciego aceptado: los tracks
    ausentes no emiten actualización y los resultados de ``observe_missing``
    descartados por el llamante quedan invisibles en las trazas, así que un candidato
    preservado simplemente reaparece con su inicio intacto en el siguiente fotograma
    presente. Las flags disparadas tri-estado usan ``None`` cuando una señal no fue evaluada
    (por ejemplo en la ruta tumbada).
    """

    activation_source: str | None = None
    onset_ns: int | None = None
    candidate_start_ns: int | None = None
    lying_since_ns: int | None = None
    event_ns: int | None = None
    candidate_elapsed_ns: int | None = None
    descent_ratio: float | None = None
    shoulder_speed_ratio: float | None = None
    trunk_rotation_deg: float | None = None
    compression_ratio: float | None = None
    descent_fired: bool | None = None
    shoulder_speed_fired: bool | None = None
    trunk_rotation_fired: bool | None = None
    compression_fired: bool | None = None
    posture_cue_fired: bool | None = None
    min_descent_ratio: float | None = None
    min_shoulder_speed_ratio_per_s: float | None = None
    min_trunk_rotation_deg: float | None = None
    min_compression_ratio: float | None = None
    recumbent_min_descent_ratio: float | None = None
    require_posture_cue: bool | None = None
    pose_gap_start_ns: int | None = None
    prior_upright_observed: bool | None = None
    since_upright_ns: int | None = None
    lying_continuity_ns: int | None = None
    candidate_outcome: str | None = None


@dataclass(frozen=True)
class FallUpdate:
    """Actualización que emite el motor: estado y evento si confirma."""
    status: FallStatus
    event: FallEvent | None
    reason: str | None
    candidate_trace: CandidateTrace | None = None


@dataclass(frozen=True)
class TrackRuleUpdate:
    """Salida de reglas por persona cuando el seguimiento independiente está activado."""

    track_id: int
    detection: Detection
    continuous: bool
    hits: int
    raw_posture: PostureResult | None
    stabilized_posture: StabilizedPosture
    fall: FallUpdate


@dataclass(frozen=True)
class AbsentTrackTrace:
    """Instantánea de solo lectura del candidato de un track ausente en este fotograma.

    Es solo de diagnóstico: no lleva ninguna decisión y vive únicamente en la
    actualización por fotograma devuelta, nunca dentro del motor entre fotogramas.
    """

    track_id: int
    trace: CandidateTrace


@dataclass(frozen=True)
class ShadowRuleUpdate:
    """Actualización de las reglas sombra tras una observación."""
    tracking: TrackingResult
    raw_posture: PostureResult | None
    stabilized_posture: StabilizedPosture
    fall: FallUpdate
    tracks: tuple[TrackRuleUpdate, ...] = ()
    absent_candidates: tuple[AbsentTrackTrace, ...] = ()
