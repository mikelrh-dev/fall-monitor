"""Model-independent settings for posture, tracking and fall rules."""

from dataclasses import dataclass, field, fields, replace
import json
import math
from pathlib import Path
from typing import Any, Mapping


_BODY_KEYPOINT_COUNT = 8


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} debe ser un entero positivo")


def _finite_range(
    value: float,
    name: str,
    *,
    minimum: float,
    maximum: float,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not minimum <= value <= maximum
    ):
        raise ValueError(f"{name} debe estar en [{minimum}, {maximum}]")


@dataclass(frozen=True)
class PostureRuleSettings:
    keypoint_confidence_threshold: float = 0.5
    lying_trunk_min_deg: float = 65.0
    lying_bbox_aspect_min: float = 1.0
    # S27/F5 experimental variants, off by default (off == current behaviour):
    # continuous compensatory LYING score over relative margins, and
    # LYING-wins tie-break for conflicting sides. See clasificador_postura.
    lying_score_enabled: bool = False
    lying_score_tau: float = 0.0
    lying_score_floor: float = -0.25
    lying_wins_side_conflict: bool = False
    lying_conflict_min_trunk_margin: float = 0.0
    standing_trunk_max_deg: float = 35.0
    standing_knee_min_deg: float = 150.0
    standing_hip_min_deg: float = 150.0
    standing_thigh_max_deg: float = 35.0
    sitting_trunk_max_deg: float = 45.0
    sitting_knee_min_deg: float = 65.0
    sitting_knee_max_deg: float = 135.0
    sitting_hip_min_deg: float = 55.0
    sitting_hip_max_deg: float = 135.0
    sitting_thigh_min_deg: float = 50.0

    def __post_init__(self) -> None:
        _finite_range(
            self.keypoint_confidence_threshold,
            "keypoint_confidence_threshold",
            minimum=0.0,
            maximum=1.0,
        )
        for name in (
            "lying_trunk_min_deg",
            "standing_trunk_max_deg",
            "standing_knee_min_deg",
            "standing_hip_min_deg",
            "standing_thigh_max_deg",
            "sitting_trunk_max_deg",
            "sitting_knee_min_deg",
            "sitting_knee_max_deg",
            "sitting_hip_min_deg",
            "sitting_hip_max_deg",
            "sitting_thigh_min_deg",
        ):
            _finite_range(getattr(self, name), name, minimum=0.0, maximum=180.0)
        if (
            isinstance(self.lying_bbox_aspect_min, bool)
            or not isinstance(self.lying_bbox_aspect_min, (int, float))
            or not math.isfinite(self.lying_bbox_aspect_min)
            or self.lying_bbox_aspect_min <= 0.0
        ):
            raise ValueError("lying_bbox_aspect_min debe ser finito y positivo")
        for name in ("lying_score_enabled", "lying_wins_side_conflict"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} debe ser bool")
        _finite_range(
            self.lying_score_tau, "lying_score_tau", minimum=-2.0, maximum=2.0
        )
        _finite_range(
            self.lying_score_floor,
            "lying_score_floor",
            minimum=-2.0,
            maximum=0.0,
        )
        _finite_range(
            self.lying_conflict_min_trunk_margin,
            "lying_conflict_min_trunk_margin",
            minimum=-1.0,
            maximum=2.0,
        )
        if self.sitting_knee_min_deg > self.sitting_knee_max_deg:
            raise ValueError("sitting_knee_min_deg debe ser <= sitting_knee_max_deg")
        if self.sitting_hip_min_deg > self.sitting_hip_max_deg:
            raise ValueError("sitting_hip_min_deg debe ser <= sitting_hip_max_deg")


@dataclass(frozen=True)
class TrackingRuleSettings:
    min_iou: float = 0.1
    max_center_shift: float = 0.75
    max_gap_ns: int = 350_000_000
    minimum_body_keypoints: int = 4
    pose_eligibility_enabled: bool = True
    association_enabled: bool = True
    bootstrap_selection_mode: str = "abstain"
    bootstrap_dominance_ratio: float = 1.3
    multi_track_enabled: bool = False
    multi_track_min_hits: int = 3

    def __post_init__(self) -> None:
        _finite_range(self.min_iou, "min_iou", minimum=0.0, maximum=1.0)
        if (
            isinstance(self.max_center_shift, bool)
            or not isinstance(self.max_center_shift, (int, float))
            or not math.isfinite(self.max_center_shift)
            or self.max_center_shift <= 0.0
        ):
            raise ValueError("max_center_shift debe ser finito y positivo")
        _positive_integer(self.max_gap_ns, "max_gap_ns")
        if (
            isinstance(self.minimum_body_keypoints, bool)
            or not isinstance(self.minimum_body_keypoints, int)
            or not 1 <= self.minimum_body_keypoints <= _BODY_KEYPOINT_COUNT
        ):
            raise ValueError(
                "minimum_body_keypoints debe estar entre 1 y "
                f"{_BODY_KEYPOINT_COUNT}"
            )
        for name in ("pose_eligibility_enabled", "association_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} debe ser booleano")
        if self.bootstrap_selection_mode not in ("abstain", "dominant"):
            raise ValueError(
                "bootstrap_selection_mode debe ser abstain o dominant"
            )
        if (
            isinstance(self.bootstrap_dominance_ratio, bool)
            or not isinstance(self.bootstrap_dominance_ratio, (int, float))
            or not math.isfinite(self.bootstrap_dominance_ratio)
            or self.bootstrap_dominance_ratio <= 1.0
        ):
            raise ValueError("bootstrap_dominance_ratio debe ser finito y > 1")
        if not isinstance(self.multi_track_enabled, bool):
            raise ValueError("multi_track_enabled debe ser booleano")
        if (
            isinstance(self.multi_track_min_hits, bool)
            or not isinstance(self.multi_track_min_hits, int)
            or self.multi_track_min_hits < 1
        ):
            raise ValueError("multi_track_min_hits debe ser un entero >= 1")


@dataclass(frozen=True)
class StabilizationRuleSettings:
    confirmation_ns: int = 300_000_000
    max_gap_ns: int = 350_000_000

    def __post_init__(self) -> None:
        _positive_integer(self.confirmation_ns, "confirmation_ns")
        _positive_integer(self.max_gap_ns, "max_gap_ns")


@dataclass(frozen=True)
class FallRuleSettings:
    min_motion_window_ns: int = 200_000_000
    max_motion_window_ns: int = 1_200_000_000
    max_gap_ns: int = 350_000_000
    candidate_unknown_tolerance_ns: int = 0
    candidate_recovery_tolerance_ns: int = 0
    pose_gap_tolerance_ns: int = 0
    motion_activation_mode: str = "paired_vertical"
    require_posture_cue: bool = True
    recumbent_activation_enabled: bool = False
    recumbent_min_descent_ratio: float = 0.6
    lying_confirmation_ns: int = 500_000_000
    candidate_timeout_ns: int = 2_000_000_000
    recovery_ns: int = 300_000_000
    min_descent_ratio: float = 0.18
    min_shoulder_speed_ratio_per_s: float = 0.35
    min_trunk_rotation_deg: float = 30.0
    min_compression_ratio: float = 0.30
    # S27/F3 experimental conditional confirmation, off by default: extend
    # the effective lying confirmation for recumbent activations and/or
    # candidates with no prior upright sample observed at activation.
    conditional_confirmation_enabled: bool = False
    conditional_confirmation_extra_ns: int = 0
    conditional_confirmation_on_recumbent: bool = False
    conditional_confirmation_on_no_prior_upright: bool = False
    # S27/F4 experimental transition-sequence confirmation, off by default:
    # confirm from accumulated raw LYING samples inside the candidate
    # window instead of requiring uninterrupted lying continuity.
    transition_sequence_enabled: bool = False
    transition_min_lying_samples: int = 2
    transition_min_lying_span_ns: int = 125_000_000

    def __post_init__(self) -> None:
        for name in (
            "min_motion_window_ns",
            "max_motion_window_ns",
            "max_gap_ns",
            "lying_confirmation_ns",
            "candidate_timeout_ns",
            "recovery_ns",
        ):
            _positive_integer(getattr(self, name), name)
        if (
            isinstance(self.candidate_unknown_tolerance_ns, bool)
            or not isinstance(self.candidate_unknown_tolerance_ns, int)
            or self.candidate_unknown_tolerance_ns < 0
        ):
            raise ValueError(
                "candidate_unknown_tolerance_ns debe ser un entero no negativo"
            )
        if (
            isinstance(self.candidate_recovery_tolerance_ns, bool)
            or not isinstance(self.candidate_recovery_tolerance_ns, int)
            or self.candidate_recovery_tolerance_ns < 0
        ):
            raise ValueError(
                "candidate_recovery_tolerance_ns debe ser un entero no negativo"
            )
        if (
            isinstance(self.pose_gap_tolerance_ns, bool)
            or not isinstance(self.pose_gap_tolerance_ns, int)
            or self.pose_gap_tolerance_ns < 0
        ):
            raise ValueError(
                "pose_gap_tolerance_ns debe ser un entero no negativo"
            )
        if not isinstance(self.require_posture_cue, bool):
            raise ValueError("require_posture_cue debe ser booleano")
        if self.motion_activation_mode not in (
            "paired_vertical",
            "single_vertical_cue",
        ):
            raise ValueError(
                "motion_activation_mode debe ser paired_vertical "
                "o single_vertical_cue"
            )
        if not isinstance(self.recumbent_activation_enabled, bool):
            raise ValueError("recumbent_activation_enabled debe ser booleano")
        for name in (
            "conditional_confirmation_enabled",
            "conditional_confirmation_on_recumbent",
            "conditional_confirmation_on_no_prior_upright",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} debe ser booleano")
        if (
            isinstance(self.conditional_confirmation_extra_ns, bool)
            or not isinstance(self.conditional_confirmation_extra_ns, int)
            or self.conditional_confirmation_extra_ns < 0
        ):
            raise ValueError(
                "conditional_confirmation_extra_ns debe ser un entero no negativo"
            )
        if not isinstance(self.transition_sequence_enabled, bool):
            raise ValueError("transition_sequence_enabled debe ser booleano")
        if (
            isinstance(self.transition_min_lying_samples, bool)
            or not isinstance(self.transition_min_lying_samples, int)
            or self.transition_min_lying_samples < 1
        ):
            raise ValueError(
                "transition_min_lying_samples debe ser un entero positivo"
            )
        if (
            isinstance(self.transition_min_lying_span_ns, bool)
            or not isinstance(self.transition_min_lying_span_ns, int)
            or self.transition_min_lying_span_ns < 0
        ):
            raise ValueError(
                "transition_min_lying_span_ns debe ser un entero no negativo"
            )
        if self.min_motion_window_ns >= self.max_motion_window_ns:
            raise ValueError(
                "min_motion_window_ns debe ser menor que max_motion_window_ns"
            )
        for name in (
            "min_descent_ratio",
            "min_shoulder_speed_ratio_per_s",
            "min_trunk_rotation_deg",
            "min_compression_ratio",
            "recumbent_min_descent_ratio",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} debe ser finito y positivo")


@dataclass(frozen=True)
class ShadowRuleSettings:
    posture: PostureRuleSettings = field(default_factory=PostureRuleSettings)
    tracking: TrackingRuleSettings = field(default_factory=TrackingRuleSettings)
    stabilization: StabilizationRuleSettings = field(
        default_factory=StabilizationRuleSettings
    )
    fall: FallRuleSettings = field(default_factory=FallRuleSettings)


_RULE_SECTIONS = {
    "posture": PostureRuleSettings,
    "tracking": TrackingRuleSettings,
    "stabilization": StabilizationRuleSettings,
    "fall": FallRuleSettings,
}


def shadow_rule_settings_from_mapping(
    values: Mapping[str, Any],
) -> ShadowRuleSettings:
    if not isinstance(values, Mapping):
        raise ValueError("la configuración del motor debe ser un objeto JSON")
    unknown_sections = set(values) - set(_RULE_SECTIONS)
    if unknown_sections:
        raise ValueError(
            "secciones desconocidas en configuración del motor: "
            + ", ".join(sorted(unknown_sections))
        )
    defaults = ShadowRuleSettings()
    updates = {}
    for section, settings_type in _RULE_SECTIONS.items():
        section_values = values.get(section, {})
        if not isinstance(section_values, Mapping):
            raise ValueError(f"{section} debe ser un objeto")
        known_fields = {item.name for item in fields(settings_type)}
        unknown_fields = set(section_values) - known_fields
        if unknown_fields:
            raise ValueError(
                f"parámetros desconocidos en {section}: "
                + ", ".join(sorted(unknown_fields))
            )
        updates[section] = replace(
            getattr(defaults, section),
            **dict(section_values),
        )
    return replace(defaults, **updates)


def load_shadow_rule_settings(path: str | Path) -> ShadowRuleSettings:
    with Path(path).open(encoding="utf-8") as source:
        values = json.load(source)
    return shadow_rule_settings_from_mapping(values)
