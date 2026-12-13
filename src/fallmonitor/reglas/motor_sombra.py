"""Opt-in composition of posture, single-person tracking and fall rules."""

from dataclasses import asdict, dataclass, replace
from typing import Sequence

from fallmonitor.contracts import Detection
from fallmonitor.reglas.agrupacion_duplicadas import agrupar_duplicadas
from fallmonitor.reglas.clasificador_postura import (
    Posture,
    PostureResult,
    classify_posture,
)
from fallmonitor.reglas.configuracion import (
    PostureRuleSettings,
    ShadowRuleSettings,
)
from fallmonitor.reglas.evento_caida import (
    CandidateTrace,
    FallDetector,
    FallEvent,
    FallStatus,
    FallUpdate,
    MotionSample,
)
from fallmonitor.reglas.seguimiento_postura import (
    MultiPersonTracker,
    PostureStabilizer,
    SinglePersonTracker,
    StabilizedPosture,
    TrackObservation,
    TrackingResult,
    _bbox_area,
)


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
    tracking: TrackingResult
    raw_posture: PostureResult | None
    stabilized_posture: StabilizedPosture
    fall: FallUpdate
    tracks: tuple[TrackRuleUpdate, ...] = ()
    absent_candidates: tuple[AbsentTrackTrace, ...] = ()


@dataclass
class _PendingConfirmation:
    """Fall event held until the stabilized posture is LYING (opt-in gate)."""

    event: FallEvent
    trace: CandidateTrace | None
    deadline_ns: int
    session_id: str


@dataclass
class _TrackContext:
    """One person's own posture history and fall detector."""

    stabilizer: PostureStabilizer
    detector: FallDetector
    # Corrección C3: primera observación del track (madurez por tiempo).
    first_seen_ns: int | None = None
    # Estadística de desplazamiento para supresión de estáticos (C5b).
    cx_min: float | None = None
    cx_max: float | None = None
    cy_min: float | None = None
    cy_max: float | None = None
    conf_sum: float = 0.0
    height_sum: float = 0.0
    n_obs: int = 0
    gate_pending: _PendingConfirmation | None = None
    last_bbox: tuple[float, float, float, float] | None = None


_FALL_RANK = {
    FallStatus.NORMAL: 0,
    FallStatus.CANDIDATE: 1,
    FallStatus.CONFIRMED: 2,
}


class ShadowRuleEngine:
    """Run new rules independently from the existing floor timer."""

    def __init__(
        self,
        *,
        confidence_threshold: float | None = None,
        settings: ShadowRuleSettings | None = None,
        tracker: SinglePersonTracker | None = None,
        stabilizer: PostureStabilizer | None = None,
        fall_detector: FallDetector | None = None,
    ) -> None:
        active_settings = settings or ShadowRuleSettings()
        if confidence_threshold is not None:
            active_settings = replace(
                active_settings,
                posture=replace(
                    active_settings.posture,
                    keypoint_confidence_threshold=confidence_threshold,
                ),
            )
        self._settings = active_settings
        self._confidence_threshold = (
            active_settings.posture.keypoint_confidence_threshold
        )
        self._tracker = tracker or SinglePersonTracker(
            settings=active_settings.tracking,
            keypoint_confidence_threshold=self._confidence_threshold,
        )
        self._stabilizer = stabilizer or PostureStabilizer(
            settings=active_settings.stabilization
        )
        self._fall_detector = fall_detector or FallDetector(
            **asdict(active_settings.fall)
        )
        self._multi_tracker = (
            MultiPersonTracker(
                settings=active_settings.tracking,
                keypoint_confidence_threshold=self._confidence_threshold,
            )
            if active_settings.tracking.multi_track_enabled
            else None
        )
        self._track_contexts: dict[int, _TrackContext] = {}
        self._dedup_last: tuple[int, tuple[float, float, float, float]] | None = None
        self._dedup_session: str | None = None
        self._single_gate_pending: _PendingConfirmation | None = None
        self._graveyard: dict[int, tuple[int, _TrackContext]] = {}
        self._graveyard_session: str | None = None

    def reset(self) -> None:
        self._tracker.reset()
        self._stabilizer.reset()
        self._fall_detector.reset()
        if self._multi_tracker is not None:
            self._multi_tracker.reset()
        self._track_contexts.clear()
        self._dedup_last = None
        self._dedup_session = None
        self._single_gate_pending = None
        self._graveyard.clear()
        self._graveyard_session = None

    def _apply_event_dedup(
        self,
        fall: FallUpdate,
        *,
        bbox: tuple[float, float, float, float],
        event_ns: int,
        session_id: str,
    ) -> FallUpdate:
        """Suppress duplicate episodes by spatial + temporal continuity.

        Opt-in (fall_dedup_window_ns=0 disables): a second event inside
        the window AND near the previous event's box (same physical fall
        fragmented across track IDs, chute03 live tracks 1 then 2) keeps
        its CONFIRMED status but carries no event. A far-away or late
        event (another person, a second real fall) is never suppressed.
        """
        window = self._settings.tracking.fall_dedup_window_ns
        if window <= 0 or fall.event is None:
            return fall
        if self._dedup_session != session_id:
            self._dedup_session = session_id
            self._dedup_last = None
        if self._dedup_last is not None:
            last_ns, last_bbox = self._dedup_last
            if event_ns - last_ns < window:
                cx = (bbox[0] + bbox[2]) / 2
                cy = (bbox[1] + bbox[3]) / 2
                last_cx = (last_bbox[0] + last_bbox[2]) / 2
                last_cy = (last_bbox[1] + last_bbox[3]) / 2
                scale = max(bbox[3] - bbox[1], last_bbox[3] - last_bbox[1], 1e-6)
                dist_rel = ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5 / scale
                if dist_rel <= self._settings.tracking.fall_dedup_max_center_dist_rel:
                    return FallUpdate(
                        fall.status,
                        None,
                        "episodio_duplicado_suprimido",
                        candidate_trace=fall.candidate_trace,
                    )
        self._dedup_last = (event_ns, tuple(bbox))
        return fall

    def _inherit_context(
        self,
        bbox: tuple[float, float, float, float],
        *,
        event_ns: int,
    ) -> _TrackContext | None:
        """Adopt a recently expired track's context for a new ID nearby.

        Episode continuity (I5): the same physical episode fragmented by
        a tracker ID change continues instead of restarting its detector.
        Opt-in; matching is temporal (window) + spatial (center distance
        relative to the larger box height, same knob as dedup).
        """
        if not self._settings.tracking.episode_inheritance_enabled:
            return None
        window = self._settings.tracking.episode_inheritance_window_ns
        rel_max = self._settings.tracking.fall_dedup_max_center_dist_rel
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        best_id: int | None = None
        best_rel = rel_max
        for old_id, (detached_ns, ctx) in list(self._graveyard.items()):
            if event_ns - detached_ns > window:
                del self._graveyard[old_id]
                continue
            if ctx.last_bbox is None:
                continue
            last = ctx.last_bbox
            last_cx = (last[0] + last[2]) / 2
            last_cy = (last[1] + last[3]) / 2
            scale = max(bbox[3] - bbox[1], last[3] - last[1], 1e-6)
            dist_rel = ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5 / scale
            if dist_rel <= best_rel:
                best_rel = dist_rel
                best_id = old_id
        if best_id is None:
            return None
        return self._graveyard.pop(best_id)[1]

    def _gate_stabilized_confirmation(
        self,
        fall: FallUpdate,
        pending: _PendingConfirmation | None,
        *,
        stabilized_posture: Posture,
        event_ns: int,
        session_id: str,
    ) -> tuple[FallUpdate, _PendingConfirmation | None]:
        """Hold a raw-confirmed event until the stabilized posture is LYING.

        Opt-in (fall_confirm_require_stabilized_lying): closes the
        raw-vs-stabilized path where a flexed/bent posture flickers raw
        LYING while the stabilized posture stays STANDING (Office_23
        live FP). Real falls emit ~stabilizer-confirmation later; if the
        stabilized LYING never arrives within the timeout, the held
        event is dropped.
        """
        if not self._settings.tracking.fall_confirm_require_stabilized_lying:
            return fall, pending
        if pending is not None and pending.session_id != session_id:
            pending = None
        if fall.event is not None:
            if stabilized_posture is Posture.LYING:
                return fall, None
            held = FallUpdate(
                fall.status,
                None,
                "confirmacion_en_espera_estabilizada",
                candidate_trace=fall.candidate_trace,
            )
            return held, _PendingConfirmation(
                event=fall.event,
                trace=fall.candidate_trace,
                deadline_ns=event_ns
                + self._settings.tracking.fall_confirm_stabilized_timeout_ns,
                session_id=session_id,
            )
        if pending is not None:
            if stabilized_posture is Posture.LYING:
                return (
                    FallUpdate(
                        FallStatus.CONFIRMED,
                        pending.event,
                        None,
                        candidate_trace=pending.trace,
                    ),
                    None,
                )
            if event_ns > pending.deadline_ns:
                return fall, None
        return fall, pending

    def interrupt(self, reason: str) -> ShadowRuleUpdate:
        """Invalidate temporal evidence after capture failure or stale input."""
        self.reset()
        tracking = TrackingResult(None, False, reason)
        stabilized = StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason)
        fall = FallUpdate(FallStatus.NORMAL, None, reason)
        return ShadowRuleUpdate(tracking, None, stabilized, fall)

    def update(
        self,
        detections: Sequence[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> ShadowRuleUpdate:
        tracking_settings = self._settings.tracking
        if tracking_settings.duplicate_grouping_enabled:
            detections = agrupar_duplicadas(
                detections,
                iou_min=tracking_settings.duplicate_grouping_iou_min,
                dist_max=tracking_settings.duplicate_grouping_max_kp_dist,
                min_common=tracking_settings.duplicate_grouping_min_common,
            )
        if self._multi_tracker is not None:
            return self._update_multi(
                detections, event_ns=event_ns, session_id=session_id
            )
        return self._update_single(
            detections, event_ns=event_ns, session_id=session_id
        )

    def _update_multi(
        self,
        detections: Sequence[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> ShadowRuleUpdate:
        assert self._multi_tracker is not None
        observations = self._multi_tracker.update(
            detections, event_ns=event_ns, session_id=session_id
        )
        absent_candidates: list[AbsentTrackTrace] = []
        for track_id in [
            track_id
            for track_id in self._track_contexts
            if track_id not in self._multi_tracker.active_ids
        ]:
            # Snapshot before dropping the context: once deleted, the
            # candidate that was alive at expiry would be invisible.
            detector = self._track_contexts[track_id].detector
            snapshot = detector.candidate_trace_snapshot(
                event_ns, "track_expirado"
            )
            if snapshot is not None:
                absent_candidates.append(AbsentTrackTrace(track_id, snapshot))
            if self._settings.tracking.episode_inheritance_enabled:
                self._graveyard[track_id] = (
                    event_ns,
                    self._track_contexts[track_id],
                )
            del self._track_contexts[track_id]

        min_hits = self._settings.tracking.multi_track_min_hits
        track_updates: list[TrackRuleUpdate] = []
        for observation in observations:
            context = self._track_contexts.get(observation.track_id)
            if context is None:
                if self._graveyard_session != session_id:
                    self._graveyard.clear()
                    self._graveyard_session = session_id
                context = self._inherit_context(
                    observation.detection.bbox, event_ns=event_ns
                )
                if context is None:
                    context = _TrackContext(
                        stabilizer=PostureStabilizer(
                            settings=self._settings.stabilization
                        ),
                        detector=FallDetector(**asdict(self._settings.fall)),
                    )
                self._track_contexts[observation.track_id] = context
            track_updates.append(
                self._process_track(
                    observation,
                    context,
                    min_hits=min_hits,
                    event_ns=event_ns,
                    session_id=session_id,
                )
            )

        if self._settings.tracking.fall_dedup_window_ns > 0:
            track_updates = [
                replace(
                    tu,
                    fall=self._apply_event_dedup(
                        tu.fall,
                        bbox=tu.detection.bbox,
                        event_ns=event_ns,
                        session_id=session_id,
                    ),
                )
                for tu in track_updates
            ]

        seen_ids = {observation.track_id for observation in observations}
        for track_id, context in self._track_contexts.items():
            if track_id in seen_ids:
                continue
            # Snapshot first: observe_missing can clear the candidate, and a
            # post-reset trace would be empty exactly when it matters.
            snapshot = context.detector.candidate_trace_snapshot(
                event_ns, "track_ausente"
            )
            if snapshot is not None:
                absent_candidates.append(AbsentTrackTrace(track_id, snapshot))
            if self._settings.fall.pose_gap_tolerance_ns > 0:
                context.detector.observe_missing(
                    event_ns=event_ns, session_id=session_id
                )

        if not track_updates:
            reason = self._multi_tracker.last_reason or "sin_deteccion"
            return ShadowRuleUpdate(
                TrackingResult(None, False, reason),
                None,
                StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason),
                FallUpdate(FallStatus.NORMAL, None, reason),
                (),
                tuple(absent_candidates),
            )

        if self._settings.tracking.primary_selection == "pose_quality":
            # Corrección C5 (opt-in): desempate por calidad de pose.
            from fallmonitor.reglas.seleccion_primaria import elegir_primaria

            primary = track_updates[
                elegir_primaria(track_updates, modo="pose_quality")
            ]
        else:
            primary = max(
                track_updates,
                key=lambda item: (
                    _FALL_RANK[item.fall.status],
                    _bbox_area(item.detection),
                ),
            )
        return ShadowRuleUpdate(
            TrackingResult(
                primary.detection,
                primary.continuous,
                None if primary.continuous else "seguimiento_multi",
            ),
            primary.raw_posture,
            primary.stabilized_posture,
            primary.fall,
            tuple(track_updates),
            tuple(absent_candidates),
        )

    def _process_track(
        self,
        observation: TrackObservation,
        context: _TrackContext,
        *,
        min_hits: int,
        event_ns: int,
        session_id: str,
    ) -> TrackRuleUpdate:
        detection = observation.detection
        raw_posture = classify_posture(
            detection,
            confidence_threshold=self._confidence_threshold,
            settings=self._settings.posture,
        )
        stabilized = context.stabilizer.update(
            raw_posture.posture,
            event_ns=event_ns,
            session_id=session_id,
        )
        if context.first_seen_ns is None:
            context.first_seen_ns = event_ns
        _x1, _y1, _x2, _y2 = detection.bbox
        _cx, _cy = (_x1 + _x2) / 2, (_y1 + _y2) / 2
        context.cx_min = _cx if context.cx_min is None else min(context.cx_min, _cx)
        context.cx_max = _cx if context.cx_max is None else max(context.cx_max, _cx)
        context.cy_min = _cy if context.cy_min is None else min(context.cy_min, _cy)
        context.cy_max = _cy if context.cy_max is None else max(context.cy_max, _cy)
        context.conf_sum += detection.confidence
        context.height_sum += (_y2 - _y1)
        context.n_obs += 1
        context.last_bbox = detection.bbox
        _ts = self._settings.tracking
        _estatico = False
        if _ts.static_track_suppression_enabled and context.n_obs >= 2:
            _edad = event_ns - context.first_seen_ns
            _altura_media = context.height_sum / context.n_obs
            _rango = max(context.cx_max - context.cx_min,
                         context.cy_max - context.cy_min)
            _estatico = (
                _edad >= _ts.static_track_min_dur_ns
                and _altura_media > 0
                and (_rango / _altura_media) < _ts.static_track_max_range_rel
                and (context.conf_sum / context.n_obs) < _ts.static_track_max_conf
            )
        min_age_ns = self._settings.tracking.multi_track_min_age_ns
        if min_age_ns > 0:
            joven = event_ns - context.first_seen_ns < min_age_ns
        else:
            joven = observation.hits < min_hits
        if _estatico:
            fall = FallUpdate(FallStatus.NORMAL, None, "estatico_suprimido")
        elif joven:
            fall = FallUpdate(FallStatus.NORMAL, None, "track_joven")
        else:
            motion_sample = self._motion_sample(
                detection,
                raw_posture,
                event_ns=event_ns,
                session_id=session_id,
                posture_override=(
                    stabilized.posture
                    if self._settings.tracking.detector_use_stabilized_posture
                    else None
                ),
            )
            if motion_sample is None:
                fall = FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "rasgos_de_movimiento_no_disponibles",
                )
            else:
                fall = context.detector.update(motion_sample)
                fall, context.gate_pending = self._gate_stabilized_confirmation(
                    fall,
                    context.gate_pending,
                    stabilized_posture=stabilized.posture,
                    event_ns=event_ns,
                    session_id=session_id,
                )
        return TrackRuleUpdate(
            track_id=observation.track_id,
            detection=detection,
            continuous=observation.continuous,
            hits=observation.hits,
            raw_posture=raw_posture,
            stabilized_posture=stabilized,
            fall=fall,
        )

    def _update_single(
        self,
        detections: Sequence[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> ShadowRuleUpdate:
        tracking = self._tracker.update(
            detections,
            event_ns=event_ns,
            session_id=session_id,
        )
        if tracking.detection is None:
            self._stabilizer.reset()
            reason = tracking.reason or "sin_deteccion"
            fall = self._fall_without_sample(
                event_ns=event_ns, session_id=session_id, reason=reason
            )
            stabilized = StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason)
            return ShadowRuleUpdate(tracking, None, stabilized, fall)

        if not tracking.continuous and tracking.reason is not None:
            self._stabilizer.reset()
            if not (
                self._settings.fall.pose_gap_tolerance_ns > 0
                and self._fall_detector.has_active_candidate
            ):
                self._fall_detector.reset()

        raw_posture = classify_posture(
            tracking.detection,
            confidence_threshold=self._confidence_threshold,
            settings=self._settings.posture,
        )
        stabilized = self._stabilizer.update(
            raw_posture.posture,
            event_ns=event_ns,
            session_id=session_id,
        )
        motion_sample = self._motion_sample(
            tracking.detection,
            raw_posture,
            event_ns=event_ns,
            session_id=session_id,
            posture_override=(
                stabilized.posture
                if self._settings.tracking.detector_use_stabilized_posture
                else None
            ),
        )
        if motion_sample is None:
            fall = self._fall_without_sample(
                event_ns=event_ns,
                session_id=session_id,
                reason="rasgos_de_movimiento_no_disponibles",
            )
        else:
            fall = self._fall_detector.update(motion_sample)
            fall, self._single_gate_pending = self._gate_stabilized_confirmation(
                fall,
                self._single_gate_pending,
                stabilized_posture=stabilized.posture,
                event_ns=event_ns,
                session_id=session_id,
            )
        fall = self._apply_event_dedup(
            fall,
            bbox=tracking.detection.bbox,
            event_ns=event_ns,
            session_id=session_id,
        )
        return ShadowRuleUpdate(tracking, raw_posture, stabilized, fall)

    def _fall_without_sample(
        self, *, event_ns: int, session_id: str, reason: str
    ) -> FallUpdate:
        """Keep an active candidate across a frame with no usable pose sample.

        With ``pose_gap_tolerance_ns`` at its default 0 this resets exactly as
        before. When opted in, a brief loss of observation no longer discards a
        candidate that the detector already started.
        """
        preserved = self._fall_detector.observe_missing(
            event_ns=event_ns, session_id=session_id
        )
        if preserved is not None:
            return preserved
        self._fall_detector.reset()
        return FallUpdate(FallStatus.NORMAL, None, reason)

    @staticmethod
    def _motion_sample(
        detection: Detection,
        posture: PostureResult,
        *,
        event_ns: int,
        session_id: str,
        posture_override: Posture | None = None,
    ) -> MotionSample | None:
        sides = (
            posture.features.left,
            posture.features.right,
        )
        visible_sides = [
            side
            for side in sides
            if side.shoulder is not None
            and side.hip is not None
            and side.trunk_angle_deg is not None
        ]
        height = posture.features.bbox_height_px
        if not visible_sides or height is None or height <= 0.0:
            return None

        torso_lengths = [
            side.torso_length_px
            for side in visible_sides
            if side.torso_length_px is not None
        ]
        if not torso_lengths:
            return None
        hip_y = sum(side.hip[1] for side in visible_sides if side.hip) / len(
            visible_sides
        )
        shoulder_y = sum(
            side.shoulder[1] for side in visible_sides if side.shoulder
        ) / len(visible_sides)
        trunk_angle = sum(
            side.trunk_angle_deg for side in visible_sides if side.trunk_angle_deg is not None
        ) / len(visible_sides)
        torso_length = sum(torso_lengths) / len(torso_lengths)
        return MotionSample(
            event_ns=event_ns,
            session_id=session_id,
            posture=posture_override if posture_override is not None else posture.posture,
            hip_y=hip_y,
            shoulder_y=shoulder_y,
            trunk_angle_deg=trunk_angle,
            person_height_px=height,
            torso_length_px=torso_length,
        )
