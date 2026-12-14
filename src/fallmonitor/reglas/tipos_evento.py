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
    """Confirmed event time and approximate onset from prior observed sample."""

    event_ns: int
    onset_estimate_ns: int
    session_id: str


@dataclass(frozen=True)
class CandidateTrace:
    """Additive snapshot of a fall candidate, captured for diagnosis only.

    Built from values already computed by the detector at its existing
    return points; it never feeds back into any decision. Accepted blind
    spot: absent tracks emit no update and ``observe_missing`` results
    discarded by the caller stay invisible in traces, so a preserved
    candidate simply reappears with its onset intact on the next present
    frame. Tri-state fired flags use ``None`` when a cue was not evaluated
    (for example on the recumbent path).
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
    """Per-person rule output when independent tracking is enabled."""

    track_id: int
    detection: Detection
    continuous: bool
    hits: int
    raw_posture: PostureResult | None
    stabilized_posture: StabilizedPosture
    fall: FallUpdate


@dataclass(frozen=True)
class AbsentTrackTrace:
    """Read-only candidate snapshot of a track absent in this frame.

    Diagnostic only: it carries no decision and lives only in the returned
    per-frame update, never inside the engine across frames.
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
