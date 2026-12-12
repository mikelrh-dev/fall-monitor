"""Opt-in composition of posture, single-person tracking and fall rules."""

from dataclasses import asdict, dataclass, replace
from typing import Sequence

from entrega_v2.contracts import Detection
from entrega_v2.reglas.clasificador_postura import (
    Posture,
    PostureResult,
    classify_posture,
)
from entrega_v2.reglas.configuracion import (
    PostureRuleSettings,
    ShadowRuleSettings,
)
from entrega_v2.reglas.evento_caida import (
    CandidateTrace,
    FallDetector,
    FallStatus,
    FallUpdate,
    MotionSample,
)
from entrega_v2.reglas.seguimiento_postura import (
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
class _TrackContext:
    """One person's own posture history and fall detector."""

    stabilizer: PostureStabilizer
    detector: FallDetector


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

    def reset(self) -> None:
        self._tracker.reset()
        self._stabilizer.reset()
        self._fall_detector.reset()
        if self._multi_tracker is not None:
            self._multi_tracker.reset()
        self._track_contexts.clear()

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
            del self._track_contexts[track_id]

        min_hits = self._settings.tracking.multi_track_min_hits
        track_updates: list[TrackRuleUpdate] = []
        for observation in observations:
            context = self._track_contexts.get(observation.track_id)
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
        if observation.hits < min_hits:
            fall = FallUpdate(FallStatus.NORMAL, None, "track_joven")
        else:
            motion_sample = self._motion_sample(
                detection,
                raw_posture,
                event_ns=event_ns,
                session_id=session_id,
            )
            if motion_sample is None:
                fall = FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "rasgos_de_movimiento_no_disponibles",
                )
            else:
                fall = context.detector.update(motion_sample)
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
        )
        if motion_sample is None:
            fall = self._fall_without_sample(
                event_ns=event_ns,
                session_id=session_id,
                reason="rasgos_de_movimiento_no_disponibles",
            )
        else:
            fall = self._fall_detector.update(motion_sample)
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
            posture=posture.posture,
            hip_y=hip_y,
            shoulder_y=shoulder_y,
            trunk_angle_deg=trunk_angle,
            person_height_px=height,
            torso_length_px=torso_length,
        )
