"""Single-person association and causal posture stabilization."""

from dataclasses import dataclass
import math

from entrega_v2.contracts import Detection
from entrega_v2.reglas.clasificador_postura import Posture


@dataclass(frozen=True)
class TrackingResult:
    detection: Detection | None
    continuous: bool
    reason: str | None


@dataclass(frozen=True)
class StabilizedPosture:
    posture: Posture
    raw_posture: Posture
    reason: str | None


def _intersection_over_union(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = (first[2] - first[0]) * (first[3] - first[1])
    area_second = (second[2] - second[0]) * (second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def _normalized_center_shift(
    first: Detection,
    second: Detection,
) -> float:
    first_center = (
        (first.bbox[0] + first.bbox[2]) / 2.0,
        (first.bbox[1] + first.bbox[3]) / 2.0,
    )
    second_center = (
        (second.bbox[0] + second.bbox[2]) / 2.0,
        (second.bbox[1] + second.bbox[3]) / 2.0,
    )
    scale = (first.height + second.height) / 2.0
    return math.hypot(
        second_center[0] - first_center[0],
        second_center[1] - first_center[1],
    ) / scale


class SinglePersonTracker:
    """Conservative one-person tracker; ambiguous frames break continuity.

    Continuity requires both sufficient box overlap and bounded center motion
    normalized by person height. This deliberately favors abstention over
    carrying one person's temporal history into another.
    """

    def __init__(
        self,
        *,
        min_iou: float = 0.1,
        max_center_shift: float = 0.75,
        max_gap_ns: int = 350_000_000,
    ) -> None:
        if not math.isfinite(min_iou) or not 0.0 <= min_iou <= 1.0:
            raise ValueError("min_iou debe ser finito y estar en [0, 1]")
        if not math.isfinite(max_center_shift) or max_center_shift <= 0.0:
            raise ValueError("max_center_shift debe ser finito y positivo")
        if isinstance(max_gap_ns, bool) or not isinstance(max_gap_ns, int) or max_gap_ns <= 0:
            raise ValueError("max_gap_ns debe ser un entero positivo")
        self._min_iou = min_iou
        self._max_center_shift = max_center_shift
        self._max_gap_ns = max_gap_ns
        self._previous: Detection | None = None
        self._last_event_ns: int | None = None
        self._session_id: str | None = None

    def reset(self) -> None:
        self._previous = None
        self._last_event_ns = None
        self._session_id = None

    def update(
        self,
        detections: tuple[Detection, ...] | list[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> TrackingResult:
        if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
            raise ValueError("event_ns debe ser un entero no negativo")
        if not session_id:
            raise ValueError("session_id no puede estar vacío")

        candidates = tuple(detections)
        if not candidates:
            self.reset()
            return TrackingResult(None, False, "sin_deteccion")
        if len(candidates) != 1:
            self.reset()
            return TrackingResult(None, False, "multiples_detecciones")

        current = candidates[0]
        if self._session_id is not None and session_id != self._session_id:
            self._remember(current, event_ns, session_id)
            return TrackingResult(current, False, "sesion_nueva")

        if self._last_event_ns is not None:
            if event_ns <= self._last_event_ns:
                self.reset()
                return TrackingResult(None, False, "timestamp_no_monotono")
            if event_ns - self._last_event_ns > self._max_gap_ns:
                self._remember(current, event_ns, session_id)
                return TrackingResult(current, False, "hueco_temporal")

        if self._previous is None:
            self._remember(current, event_ns, session_id)
            return TrackingResult(current, False, None)

        same_target = (
            _intersection_over_union(self._previous.bbox, current.bbox) >= self._min_iou
            and _normalized_center_shift(self._previous, current)
            <= self._max_center_shift
        )
        self._remember(current, event_ns, session_id)
        if not same_target:
            return TrackingResult(current, False, "asociacion_rechazada")
        return TrackingResult(current, True, None)

    def _remember(self, detection: Detection, event_ns: int, session_id: str) -> None:
        self._previous = detection
        self._last_event_ns = event_ns
        self._session_id = session_id


class PostureStabilizer:
    """Confirm a posture only after causal persistence in one session."""

    def __init__(
        self,
        *,
        confirmation_ns: int = 300_000_000,
        max_gap_ns: int = 350_000_000,
    ) -> None:
        for value, name in (
            (confirmation_ns, "confirmation_ns"),
            (max_gap_ns, "max_gap_ns"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo")
        self._confirmation_ns = confirmation_ns
        self._max_gap_ns = max_gap_ns
        self._candidate: Posture | None = None
        self._candidate_start_ns: int | None = None
        self._last_event_ns: int | None = None
        self._session_id: str | None = None

    def reset(self) -> None:
        self._candidate = None
        self._candidate_start_ns = None
        self._last_event_ns = None
        self._session_id = None

    def update(
        self,
        raw_posture: Posture,
        *,
        event_ns: int,
        session_id: str,
    ) -> StabilizedPosture:
        if not isinstance(raw_posture, Posture):
            raise ValueError("raw_posture debe ser Posture")
        if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
            raise ValueError("event_ns debe ser un entero no negativo")
        if not session_id:
            raise ValueError("session_id no puede estar vacío")

        if self._session_id is not None and session_id != self._session_id:
            self._clear_candidate()
            self._session_id = session_id
            self._last_event_ns = event_ns
            reason = "sesion_nueva"
        elif self._last_event_ns is not None and event_ns <= self._last_event_ns:
            self._clear_candidate()
            self._last_event_ns = None
            return StabilizedPosture(
                Posture.UNKNOWN,
                raw_posture,
                "timestamp_no_monotono",
            )
        elif (
            self._last_event_ns is not None
            and event_ns - self._last_event_ns > self._max_gap_ns
        ):
            self._clear_candidate()
            self._last_event_ns = event_ns
            reason = "hueco_temporal"
        else:
            self._session_id = session_id
            self._last_event_ns = event_ns
            reason = None

        if raw_posture is Posture.UNKNOWN:
            self._clear_candidate()
            return StabilizedPosture(
                Posture.UNKNOWN,
                raw_posture,
                "pose_no_fiable",
            )

        if raw_posture is not self._candidate:
            self._candidate = raw_posture
            self._candidate_start_ns = event_ns
            return StabilizedPosture(
                Posture.UNKNOWN,
                raw_posture,
                reason or "confirmacion_pendiente",
            )

        assert self._candidate_start_ns is not None
        if event_ns - self._candidate_start_ns < self._confirmation_ns:
            return StabilizedPosture(
                Posture.UNKNOWN,
                raw_posture,
                reason or "confirmacion_pendiente",
            )
        return StabilizedPosture(raw_posture, raw_posture, None)

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_start_ns = None
