"""Opt-in composition of posture, single-person tracking and fall rules."""

from dataclasses import dataclass
from typing import Sequence

from entrega_v2.contracts import Detection
from entrega_v2.reglas.clasificador_postura import (
    Posture,
    PostureResult,
    classify_posture,
)
from entrega_v2.reglas.evento_caida import (
    FallDetector,
    FallStatus,
    FallUpdate,
    MotionSample,
)
from entrega_v2.reglas.seguimiento_postura import (
    PostureStabilizer,
    SinglePersonTracker,
    StabilizedPosture,
    TrackingResult,
)


@dataclass(frozen=True)
class ShadowRuleUpdate:
    tracking: TrackingResult
    raw_posture: PostureResult | None
    stabilized_posture: StabilizedPosture
    fall: FallUpdate


class ShadowRuleEngine:
    """Run new rules independently from the existing floor timer."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.5,
        tracker: SinglePersonTracker | None = None,
        stabilizer: PostureStabilizer | None = None,
        fall_detector: FallDetector | None = None,
    ) -> None:
        self._confidence_threshold = confidence_threshold
        self._tracker = tracker or SinglePersonTracker()
        self._stabilizer = stabilizer or PostureStabilizer()
        self._fall_detector = fall_detector or FallDetector()

    def reset(self) -> None:
        self._tracker.reset()
        self._stabilizer.reset()
        self._fall_detector.reset()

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
        tracking = self._tracker.update(
            detections,
            event_ns=event_ns,
            session_id=session_id,
        )
        if tracking.detection is None:
            self._stabilizer.reset()
            self._fall_detector.reset()
            reason = tracking.reason or "sin_deteccion"
            stabilized = StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason)
            fall = FallUpdate(FallStatus.NORMAL, None, reason)
            return ShadowRuleUpdate(tracking, None, stabilized, fall)

        if not tracking.continuous and tracking.reason is not None:
            self._stabilizer.reset()
            self._fall_detector.reset()

        raw_posture = classify_posture(
            tracking.detection,
            confidence_threshold=self._confidence_threshold,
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
            self._fall_detector.reset()
            fall = FallUpdate(
                FallStatus.NORMAL,
                None,
                "rasgos_de_movimiento_no_disponibles",
            )
        else:
            fall = self._fall_detector.update(motion_sample)
        return ShadowRuleUpdate(tracking, raw_posture, stabilized, fall)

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

        hip_y = sum(side.hip[1] for side in visible_sides if side.hip) / len(
            visible_sides
        )
        shoulder_y = sum(
            side.shoulder[1] for side in visible_sides if side.shoulder
        ) / len(visible_sides)
        trunk_angle = sum(
            side.trunk_angle_deg for side in visible_sides if side.trunk_angle_deg is not None
        ) / len(visible_sides)
        return MotionSample(
            event_ns=event_ns,
            session_id=session_id,
            posture=posture.posture,
            hip_y=hip_y,
            shoulder_y=shoulder_y,
            trunk_angle_deg=trunk_angle,
            person_height_px=height,
        )
