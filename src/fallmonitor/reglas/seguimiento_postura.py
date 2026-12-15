"""Asociación de una sola persona y estabilización causal de postura."""

from dataclasses import dataclass, replace
import math

from fallmonitor.contracts import Detection
from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import (
    StabilizationRuleSettings,
    TrackingRuleSettings,
)
from fallmonitor.reglas.postura import intersection_over_union as _intersection_over_union


_BODY_KEYPOINT_INDICES = (5, 6, 11, 12, 13, 14, 15, 16)


@dataclass(frozen=True)
class TrackingResult:
    """Resultado de asociar detecciones a tracks en un fotograma."""
    detection: Detection | None
    continuous: bool
    reason: str | None


@dataclass(frozen=True)
class StabilizedPosture:
    """Postura estabilizada tras aplicar la ventana temporal."""
    posture: Posture
    raw_posture: Posture
    reason: str | None


def _bbox_area(detection: Detection) -> float:
    left, top, right, bottom = detection.bbox
    return max(0.0, right - left) * max(0.0, bottom - top)


def _has_reliable_body_pose(
    detection: Detection,
    *,
    keypoint_confidence_threshold: float,
    minimum_body_keypoints: int,
) -> bool:
    """Comprobación compartida de elegibilidad de pose para los trackers individual y múltiple."""
    reliable_keypoints = sum(
        detection.keypoints[index].confidence >= keypoint_confidence_threshold
        for index in _BODY_KEYPOINT_INDICES
    )
    return reliable_keypoints >= minimum_body_keypoints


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
    """Tracker conservador de una sola persona; los fotogramas ambiguos rompen la continuidad.

    La continuidad exige suficiente solape de cajas y movimiento del centro acotado
    normalizado por la altura de la persona. Esto favorece deliberadamente la abstención frente a
    llevar el historial temporal de una persona al de otra.
    """

    def __init__(
        self,
        *,
        settings: TrackingRuleSettings | None = None,
        min_iou: float | None = None,
        max_center_shift: float | None = None,
        max_gap_ns: int | None = None,
        keypoint_confidence_threshold: float = 0.5,
    ) -> None:
        active_settings = settings or TrackingRuleSettings()
        overrides = {}
        if min_iou is not None:
            overrides["min_iou"] = min_iou
        if max_center_shift is not None:
            overrides["max_center_shift"] = max_center_shift
        if max_gap_ns is not None:
            overrides["max_gap_ns"] = max_gap_ns
        if overrides:
            active_settings = replace(active_settings, **overrides)
        if (
            isinstance(keypoint_confidence_threshold, bool)
            or not isinstance(keypoint_confidence_threshold, (int, float))
            or not math.isfinite(keypoint_confidence_threshold)
            or not 0.0 <= keypoint_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "keypoint_confidence_threshold debe ser finito y estar en [0, 1]"
            )
        self._settings = active_settings
        self._keypoint_confidence_threshold = keypoint_confidence_threshold
        self._min_iou = active_settings.min_iou
        self._max_center_shift = active_settings.max_center_shift
        self._max_gap_ns = active_settings.max_gap_ns
        self._previous: Detection | None = None
        self._last_event_ns: int | None = None
        self._session_id: str | None = None

    def reset(self) -> None:
        """Reinicia el tracker de una sola persona."""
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
        """Actualiza el tracker con las detecciones y devuelve el resultado."""
        if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
            raise ValueError("event_ns debe ser un entero no negativo")
        if not session_id:
            raise ValueError("session_id no puede estar vacío")

        detections = tuple(detections)
        if not detections:
            self.reset()
            return TrackingResult(None, False, "sin_deteccion")

        candidates = (
            tuple(
                detection
                for detection in detections
                if self._has_reliable_body_pose(detection)
            )
            if self._settings.pose_eligibility_enabled
            else detections
        )
        if not candidates:
            self.reset()
            return TrackingResult(None, False, "pose_no_elegible")

        discontinuity_reason = None
        if self._session_id is not None and session_id != self._session_id:
            self.reset()
            discontinuity_reason = "sesion_nueva"
        elif self._last_event_ns is not None:
            if event_ns <= self._last_event_ns:
                self.reset()
                return TrackingResult(None, False, "timestamp_no_monotono")
            if event_ns - self._last_event_ns > self._max_gap_ns:
                self.reset()
                discontinuity_reason = "hueco_temporal"

        if len(candidates) > 1:
            if (
                not self._settings.association_enabled
                or discontinuity_reason is not None
                or self._previous is None
            ):
                bootstrapped = self._bootstrap_candidate(candidates)
                if bootstrapped is None:
                    self.reset()
                    return TrackingResult(None, False, "multiples_detecciones")
                self._remember(bootstrapped, event_ns, session_id)
                return TrackingResult(bootstrapped, False, discontinuity_reason)
            associated = tuple(
                detection
                for detection in candidates
                if self._same_target(self._previous, detection)
            )
            if len(associated) != 1:
                self.reset()
                return TrackingResult(None, False, "multiples_detecciones")
            current = associated[0]
        else:
            current = candidates[0]

        if discontinuity_reason is not None:
            self._remember(current, event_ns, session_id)
            return TrackingResult(current, False, discontinuity_reason)

        if self._previous is None:
            self._remember(current, event_ns, session_id)
            return TrackingResult(current, False, None)

        same_target = self._same_target(self._previous, current)
        self._remember(current, event_ns, session_id)
        if not same_target:
            return TrackingResult(current, False, "asociacion_rechazada")
        return TrackingResult(current, True, None)

    def _has_reliable_body_pose(self, detection: Detection) -> bool:
        return _has_reliable_body_pose(
            detection,
            keypoint_confidence_threshold=self._keypoint_confidence_threshold,
            minimum_body_keypoints=self._settings.minimum_body_keypoints,
        )

    def _bootstrap_candidate(
        self, candidates: tuple[Detection, ...]
    ) -> Detection | None:
        """Elige un objetivo claramente dominante cuando aún no existe continuidad.

        Esto solo resuelve el caso en que un candidato es notablemente mayor que
        cualquier otro cuerpo plausible; los candidatos comparables siguen absteniéndose para que el
        historial de una persona nunca se lleve a otra.
        """
        if self._settings.bootstrap_selection_mode != "dominant":
            return None
        ranked = sorted(candidates, key=_bbox_area, reverse=True)
        if len(ranked) < 2:
            return ranked[0] if ranked else None
        if _bbox_area(ranked[0]) >= (
            self._settings.bootstrap_dominance_ratio * _bbox_area(ranked[1])
        ):
            return ranked[0]
        return None

    def _same_target(self, previous: Detection, current: Detection) -> bool:
        return _same_target(
            previous,
            current,
            min_iou=self._min_iou,
            max_center_shift=self._max_center_shift,
        )

    def _remember(self, detection: Detection, event_ns: int, session_id: str) -> None:
        self._previous = detection
        self._last_event_ns = event_ns
        self._session_id = session_id


def _same_target(
    previous: Detection,
    current: Detection,
    *,
    min_iou: float,
    max_center_shift: float,
) -> bool:
    """Criterio de identidad compartido: suficiente solape y movimiento del centro acotado."""
    return (
        _intersection_over_union(previous.bbox, current.bbox) >= min_iou
        and _normalized_center_shift(previous, current) <= max_center_shift
    )


@dataclass(frozen=True)
class TrackObservation:
    """Detección de una persona para este fotograma, con su ID persistente."""

    track_id: int
    detection: Detection
    hits: int
    continuous: bool


@dataclass
class _TrackState:
    track_id: int
    detection: Detection
    last_event_ns: int
    hits: int


class MultiPersonTracker:
    """Tracks independientes por persona con asociación voraz por IoU.

    La continuidad de identidad viene del emparejamiento uno a uno por solape de cajas más una
    cota al movimiento del centro, de modo que dos personas no pueden reclamar el mismo track en un
    fotograma. Un track sobrevive a ausencias breves (oclusiones) hasta ``max_gap_ns`` y
    acumula ``hits``; las reglas de caída solo evalúan tracks que alcanzan
    ``multi_track_min_hits``, así que una detección espuria de un solo fotograma no puede disparar
    una alarma. Nada aquí depende de un dataset concreto.
    """

    def __init__(
        self,
        *,
        settings: TrackingRuleSettings | None = None,
        keypoint_confidence_threshold: float = 0.5,
    ) -> None:
        active_settings = settings or TrackingRuleSettings()
        if (
            isinstance(keypoint_confidence_threshold, bool)
            or not isinstance(keypoint_confidence_threshold, (int, float))
            or not math.isfinite(keypoint_confidence_threshold)
            or not 0.0 <= keypoint_confidence_threshold <= 1.0
        ):
            raise ValueError(
                "keypoint_confidence_threshold debe ser finito y estar en [0, 1]"
            )
        self._settings = active_settings
        self._keypoint_confidence_threshold = keypoint_confidence_threshold
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1
        self._session_id: str | None = None
        self._last_event_ns: int | None = None
        self._last_reason: str | None = None

    def reset(self) -> None:
        """Reinicia todos los tracks."""
        self._tracks.clear()
        self._next_id = 1
        self._session_id = None
        self._last_event_ns = None
        self._last_reason = None

    @property
    def active_ids(self) -> frozenset[int]:
        """IDs de tracks activos ahora mismo."""
        return frozenset(self._tracks)

    @property
    def last_reason(self) -> str | None:
        """Por qué este fotograma no produjo observación, si no produjo ninguna."""
        return self._last_reason

    def update(
        self,
        detections: tuple[Detection, ...] | list[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> tuple[TrackObservation, ...]:
        """Asocia las detecciones a los tracks y devuelve el resultado."""
        if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
            raise ValueError("event_ns debe ser un entero no negativo")
        if not session_id:
            raise ValueError("session_id no puede estar vacío")

        detections = tuple(detections)
        if self._session_id is not None and session_id != self._session_id:
            self.reset()
        if self._last_event_ns is not None and event_ns <= self._last_event_ns:
            self.reset()
            return ()
        self._session_id = session_id
        self._last_event_ns = event_ns
        self._expire(event_ns)

        candidates = (
            tuple(
                detection
                for detection in detections
                if _has_reliable_body_pose(
                    detection,
                    keypoint_confidence_threshold=self._keypoint_confidence_threshold,
                    minimum_body_keypoints=self._settings.minimum_body_keypoints,
                )
            )
            if self._settings.pose_eligibility_enabled
            else detections
        )
        if not candidates:
            self._expire(event_ns)
            self._last_reason = (
                "sin_deteccion" if not detections else "pose_no_elegible"
            )
            return ()

        # One-to-one greedy association, highest overlap first.
        pairs = []
        for track_id, track in self._tracks.items():
            for index, detection in enumerate(candidates):
                if _same_target(
                    track.detection,
                    detection,
                    min_iou=self._settings.min_iou,
                    max_center_shift=self._settings.max_center_shift,
                ):
                    pairs.append(
                        (
                            _intersection_over_union(
                                track.detection.bbox, detection.bbox
                            ),
                            track_id,
                            index,
                        )
                    )
        pairs.sort(key=lambda pair: pair[0], reverse=True)
        matched_tracks: dict[int, int] = {}
        matched_detections: set[int] = set()
        for _overlap, track_id, index in pairs:
            if track_id in matched_tracks or index in matched_detections:
                continue
            matched_tracks[track_id] = index
            matched_detections.add(index)

        observations: list[TrackObservation] = []
        for track_id, index in matched_tracks.items():
            track = self._tracks[track_id]
            track.detection = candidates[index]
            track.last_event_ns = event_ns
            track.hits += 1
            observations.append(
                TrackObservation(
                    track_id=track_id,
                    detection=track.detection,
                    hits=track.hits,
                    continuous=True,
                )
            )

        for index, detection in enumerate(candidates):
            if index in matched_detections:
                continue
            track = _TrackState(
                track_id=self._next_id,
                detection=detection,
                last_event_ns=event_ns,
                hits=1,
            )
            self._tracks[track.track_id] = track
            self._next_id += 1
            observations.append(
                TrackObservation(
                    track_id=track.track_id,
                    detection=detection,
                    hits=1,
                    continuous=False,
                )
            )

        self._last_reason = None
        observations.sort(key=lambda observation: observation.track_id)
        return tuple(observations)

    def _expire(self, event_ns: int) -> None:
        for track_id in [
            track_id
            for track_id, track in self._tracks.items()
            if event_ns - track.last_event_ns > self._settings.max_gap_ns
        ]:
            del self._tracks[track_id]


class PostureStabilizer:
    """Confirma una postura solo tras persistencia causal en una sesión."""

    def __init__(
        self,
        *,
        settings: StabilizationRuleSettings | None = None,
        confirmation_ns: int | None = None,
        max_gap_ns: int | None = None,
    ) -> None:
        active_settings = settings or StabilizationRuleSettings()
        overrides = {}
        if confirmation_ns is not None:
            overrides["confirmation_ns"] = confirmation_ns
        if max_gap_ns is not None:
            overrides["max_gap_ns"] = max_gap_ns
        if overrides:
            active_settings = replace(active_settings, **overrides)
        self._confirmation_ns = active_settings.confirmation_ns
        self._max_gap_ns = active_settings.max_gap_ns
        self._candidate: Posture | None = None
        self._candidate_start_ns: int | None = None
        self._last_event_ns: int | None = None
        self._session_id: str | None = None
        self._stable_posture: Posture | None = None
        self._stable_event_ns: int | None = None

    def reset(self) -> None:
        """Reinicia la estabilización (ventana temporal vacía)."""
        self._candidate = None
        self._candidate_start_ns = None
        self._last_event_ns = None
        self._session_id = None
        self._stable_posture = None
        self._stable_event_ns = None

    def update(
        self,
        raw_posture: Posture,
        *,
        event_ns: int,
        session_id: str,
    ) -> StabilizedPosture:
        """Añade una observación y devuelve la postura estabilizada."""
        if not isinstance(raw_posture, Posture):
            raise ValueError("raw_posture debe ser Posture")
        if isinstance(event_ns, bool) or not isinstance(event_ns, int) or event_ns < 0:
            raise ValueError("event_ns debe ser un entero no negativo")
        if not session_id:
            raise ValueError("session_id no puede estar vacío")

        if self._session_id is not None and session_id != self._session_id:
            self._clear_candidate()
            self._clear_stable_posture()
            self._session_id = session_id
            self._last_event_ns = event_ns
            reason = "sesion_nueva"
        elif self._last_event_ns is not None and event_ns <= self._last_event_ns:
            self._clear_candidate()
            self._clear_stable_posture()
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
            self._clear_stable_posture()
            self._last_event_ns = event_ns
            reason = "hueco_temporal"
        else:
            self._session_id = session_id
            self._last_event_ns = event_ns
            reason = None

        if raw_posture is Posture.UNKNOWN:
            self._clear_candidate()
            if self._has_recent_stable_posture(event_ns):
                return StabilizedPosture(
                    self._stable_posture,
                    raw_posture,
                    "pose_no_fiable_transitoria",
                )
            self._clear_stable_posture()
            return StabilizedPosture(
                Posture.UNKNOWN,
                raw_posture,
                "pose_no_fiable",
            )

        if raw_posture is not self._candidate:
            self._candidate = raw_posture
            self._candidate_start_ns = event_ns
            return StabilizedPosture(
                self._stable_posture
                if self._has_recent_stable_posture(event_ns)
                else Posture.UNKNOWN,
                raw_posture,
                reason or "confirmacion_pendiente",
            )

        assert self._candidate_start_ns is not None
        if event_ns - self._candidate_start_ns < self._confirmation_ns:
            return StabilizedPosture(
                self._stable_posture
                if self._has_recent_stable_posture(event_ns)
                else Posture.UNKNOWN,
                raw_posture,
                reason or "confirmacion_pendiente",
            )
        self._stable_posture = raw_posture
        self._stable_event_ns = event_ns
        return StabilizedPosture(raw_posture, raw_posture, None)

    def _has_recent_stable_posture(self, event_ns: int) -> bool:
        return (
            self._stable_posture is not None
            and self._stable_event_ns is not None
            and event_ns - self._stable_event_ns <= self._max_gap_ns
        )

    def _clear_stable_posture(self) -> None:
        self._stable_posture = None
        self._stable_event_ns = None

    def _clear_candidate(self) -> None:
        self._candidate = None
        self._candidate_start_ns = None
