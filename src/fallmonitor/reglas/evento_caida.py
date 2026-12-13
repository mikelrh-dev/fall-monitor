"""Causal fall-event detection from posture and geometric motion samples."""

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math

from fallmonitor.reglas.clasificador_postura import Posture


@dataclass(frozen=True)
class MotionSample:
    event_ns: int
    session_id: str
    posture: Posture
    hip_y: float
    shoulder_y: float
    trunk_angle_deg: float
    person_height_px: float
    torso_length_px: float

    def __post_init__(self) -> None:
        if (
            isinstance(self.event_ns, bool)
            or not isinstance(self.event_ns, int)
            or self.event_ns < 0
        ):
            raise ValueError("event_ns debe ser un entero no negativo")
        if not self.session_id:
            raise ValueError("session_id no puede estar vacío")
        if not isinstance(self.posture, Posture):
            raise ValueError("posture debe ser Posture")
        for value, name in (
            (self.hip_y, "hip_y"),
            (self.shoulder_y, "shoulder_y"),
            (self.trunk_angle_deg, "trunk_angle_deg"),
            (self.person_height_px, "person_height_px"),
            (self.torso_length_px, "torso_length_px"),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} debe ser finito")
        if self.person_height_px <= 0.0:
            raise ValueError("person_height_px debe ser positivo")
        if self.torso_length_px <= 0.0:
            raise ValueError("torso_length_px debe ser positivo")


class FallStatus(str, Enum):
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
    status: FallStatus
    event: FallEvent | None
    reason: str | None
    candidate_trace: CandidateTrace | None = None


class FallDetector:
    """Emit one probable-fall event after motion and sustained lying evidence.

    The seed thresholds are hypotheses, not calibrated values. The reported
    event time is when confirmation becomes observable; onset is approximate.
    """

    def __init__(
        self,
        *,
        min_motion_window_ns: int = 200_000_000,
        max_motion_window_ns: int = 1_200_000_000,
        max_gap_ns: int = 350_000_000,
        candidate_unknown_tolerance_ns: int = 0,
        candidate_unknown_expiry_ns: int = 0,
        candidate_recovery_tolerance_ns: int = 0,
        pose_gap_tolerance_ns: int = 0,
        motion_activation_mode: str = "paired_vertical",
        require_posture_cue: bool = True,
        recumbent_activation_enabled: bool = False,
        recumbent_min_descent_ratio: float = 0.6,
        lying_confirmation_ns: int = 500_000_000,
        candidate_timeout_ns: int = 2_000_000_000,
        recovery_ns: int = 300_000_000,
        min_descent_ratio: float = 0.18,
        min_shoulder_speed_ratio_per_s: float = 0.35,
        min_trunk_rotation_deg: float = 30.0,
        min_compression_ratio: float = 0.30,
        conditional_confirmation_enabled: bool = False,
        conditional_confirmation_extra_ns: int = 0,
        conditional_confirmation_on_recumbent: bool = False,
        conditional_confirmation_on_no_prior_upright: bool = False,
        transition_sequence_enabled: bool = False,
        transition_min_lying_samples: int = 2,
        transition_min_lying_span_ns: int = 125_000_000,
    ) -> None:
        for value, name in (
            (min_motion_window_ns, "min_motion_window_ns"),
            (max_motion_window_ns, "max_motion_window_ns"),
            (max_gap_ns, "max_gap_ns"),
            (lying_confirmation_ns, "lying_confirmation_ns"),
            (candidate_timeout_ns, "candidate_timeout_ns"),
            (recovery_ns, "recovery_ns"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} debe ser un entero positivo")
        if (
            isinstance(candidate_unknown_tolerance_ns, bool)
            or not isinstance(candidate_unknown_tolerance_ns, int)
            or candidate_unknown_tolerance_ns < 0
        ):
            raise ValueError(
                "candidate_unknown_tolerance_ns debe ser un entero no negativo"
            )
        if (
            isinstance(candidate_unknown_expiry_ns, bool)
            or not isinstance(candidate_unknown_expiry_ns, int)
            or candidate_unknown_expiry_ns < 0
        ):
            raise ValueError(
                "candidate_unknown_expiry_ns debe ser un entero no negativo"
            )
        if (
            isinstance(candidate_recovery_tolerance_ns, bool)
            or not isinstance(candidate_recovery_tolerance_ns, int)
            or candidate_recovery_tolerance_ns < 0
        ):
            raise ValueError(
                "candidate_recovery_tolerance_ns debe ser un entero no negativo"
            )
        if (
            isinstance(pose_gap_tolerance_ns, bool)
            or not isinstance(pose_gap_tolerance_ns, int)
            or pose_gap_tolerance_ns < 0
        ):
            raise ValueError(
                "pose_gap_tolerance_ns debe ser un entero no negativo"
            )
        if not isinstance(require_posture_cue, bool):
            raise ValueError("require_posture_cue debe ser booleano")
        if motion_activation_mode not in (
            "paired_vertical",
            "single_vertical_cue",
        ):
            raise ValueError(
                "motion_activation_mode debe ser paired_vertical "
                "o single_vertical_cue"
            )
        if not isinstance(recumbent_activation_enabled, bool):
            raise ValueError("recumbent_activation_enabled debe ser booleano")
        for value, name in (
            (conditional_confirmation_enabled, "conditional_confirmation_enabled"),
            (conditional_confirmation_on_recumbent, "conditional_confirmation_on_recumbent"),
            (
                conditional_confirmation_on_no_prior_upright,
                "conditional_confirmation_on_no_prior_upright",
            ),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} debe ser booleano")
        if (
            isinstance(conditional_confirmation_extra_ns, bool)
            or not isinstance(conditional_confirmation_extra_ns, int)
            or conditional_confirmation_extra_ns < 0
        ):
            raise ValueError(
                "conditional_confirmation_extra_ns debe ser un entero no negativo"
            )
        if not isinstance(transition_sequence_enabled, bool):
            raise ValueError("transition_sequence_enabled debe ser booleano")
        if (
            isinstance(transition_min_lying_samples, bool)
            or not isinstance(transition_min_lying_samples, int)
            or transition_min_lying_samples < 1
        ):
            raise ValueError(
                "transition_min_lying_samples debe ser un entero positivo"
            )
        if (
            isinstance(transition_min_lying_span_ns, bool)
            or not isinstance(transition_min_lying_span_ns, int)
            or transition_min_lying_span_ns < 0
        ):
            raise ValueError(
                "transition_min_lying_span_ns debe ser un entero no negativo"
            )
        if (
            isinstance(recumbent_min_descent_ratio, bool)
            or not math.isfinite(recumbent_min_descent_ratio)
            or recumbent_min_descent_ratio <= 0.0
        ):
            raise ValueError(
                "recumbent_min_descent_ratio debe ser finito y positivo"
            )
        if min_motion_window_ns >= max_motion_window_ns:
            raise ValueError(
                "min_motion_window_ns debe ser menor que max_motion_window_ns"
            )
        for value, name in (
            (min_descent_ratio, "min_descent_ratio"),
            (min_shoulder_speed_ratio_per_s, "min_shoulder_speed_ratio_per_s"),
            (min_trunk_rotation_deg, "min_trunk_rotation_deg"),
            (min_compression_ratio, "min_compression_ratio"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} debe ser finito y positivo")

        self._min_motion_window_ns = min_motion_window_ns
        self._max_motion_window_ns = max_motion_window_ns
        self._max_gap_ns = max_gap_ns
        self._candidate_unknown_tolerance_ns = candidate_unknown_tolerance_ns
        self._candidate_unknown_expiry_ns = candidate_unknown_expiry_ns
        self._candidate_recovery_tolerance_ns = candidate_recovery_tolerance_ns
        self._pose_gap_tolerance_ns = pose_gap_tolerance_ns
        self._motion_activation_mode = motion_activation_mode
        self._require_posture_cue = require_posture_cue
        self._recumbent_activation_enabled = recumbent_activation_enabled
        self._recumbent_min_descent_ratio = recumbent_min_descent_ratio
        self._lying_confirmation_ns = lying_confirmation_ns
        self._candidate_timeout_ns = candidate_timeout_ns
        self._recovery_ns = recovery_ns
        self._min_descent_ratio = min_descent_ratio
        self._min_shoulder_speed_ratio_per_s = min_shoulder_speed_ratio_per_s
        self._min_trunk_rotation_deg = min_trunk_rotation_deg
        self._min_compression_ratio = min_compression_ratio
        self._conditional_confirmation_enabled = conditional_confirmation_enabled
        self._conditional_confirmation_extra_ns = conditional_confirmation_extra_ns
        self._conditional_confirmation_on_recumbent = (
            conditional_confirmation_on_recumbent
        )
        self._conditional_confirmation_on_no_prior_upright = (
            conditional_confirmation_on_no_prior_upright
        )
        self._candidate_prior_upright_observed = False
        self._transition_sequence_enabled = transition_sequence_enabled
        self._transition_min_lying_samples = transition_min_lying_samples
        self._transition_min_lying_span_ns = transition_min_lying_span_ns
        self._candidate_lying_count = 0
        self._candidate_lying_first_ns: int | None = None
        self._candidate_lying_last_ns: int | None = None
        self._samples: deque[MotionSample] = deque()
        self._last_event_ns: int | None = None
        self._session_id: str | None = None
        self._candidate_onset_ns: int | None = None
        self._candidate_start_ns: int | None = None
        self._candidate_unknown_since_ns: int | None = None
        self._candidate_recovery_since_ns: int | None = None
        self._lying_since_ns: int | None = None
        self._latched = False
        self._recovery_start_ns: int | None = None
        self._gap_start_ns: int | None = None
        self._trace_activation_source: str | None = None
        self._trace_descent_ratio: float | None = None
        self._trace_shoulder_speed_ratio: float | None = None
        self._trace_trunk_rotation_deg: float | None = None
        self._trace_compression_ratio: float | None = None
        self._trace_descent_fired: bool | None = None
        self._trace_shoulder_speed_fired: bool | None = None
        self._trace_trunk_rotation_fired: bool | None = None
        self._trace_compression_fired: bool | None = None
        self._trace_posture_cue_fired: bool | None = None

    @property
    def has_active_candidate(self) -> bool:
        return self._candidate_start_ns is not None or self._latched

    def observe_missing(self, *, event_ns: int, session_id: str) -> FallUpdate | None:
        """Preserve an active candidate across a gap with no usable pose sample.

        This never invents geometry: it only keeps the existing candidate alive
        while consecutive frames carry no reliable observation, bounded by
        ``pose_gap_tolerance_ns``. Returns ``None`` when the gap cannot be
        tolerated, meaning the caller should reset the detector as before.
        """
        if self._pose_gap_tolerance_ns <= 0:
            return None
        if self._session_id is not None and session_id != self._session_id:
            return None
        if not self.has_active_candidate:
            return None
        if self._last_event_ns is None or event_ns <= self._last_event_ns:
            return None
        if self._gap_start_ns is None:
            self._gap_start_ns = event_ns
        if event_ns - self._gap_start_ns > self._pose_gap_tolerance_ns:
            return None
        # Advance the clock so a later real sample does not see a huge gap, but
        # keep the candidate and its onset estimate untouched.
        self._last_event_ns = event_ns
        if self._latched:
            return FallUpdate(FallStatus.CONFIRMED, None, "pose_no_fiable")
        if (
            self._candidate_start_ns is not None
            and event_ns - self._candidate_start_ns > self._candidate_timeout_ns
        ):
            self._clear_candidate()
            self._gap_start_ns = None
            return None
        trace = self._candidate_trace(event_ns, "pose_no_fiable")
        return FallUpdate(
            FallStatus.CANDIDATE, None, "pose_no_fiable", candidate_trace=trace
        )

    def candidate_trace_snapshot(
        self, event_ns: int, outcome: str
    ) -> CandidateTrace | None:
        """Read-only candidate snapshot for diagnosis; never mutates state.

        Unlike ``observe_missing`` this neither advances the clock nor clears
        anything: it only formats the values the detector already holds.
        """
        return self._candidate_trace(event_ns, outcome)

    def reset(self) -> None:
        self._samples.clear()
        self._last_event_ns = None
        self._session_id = None
        self._clear_candidate()
        self._latched = False
        self._recovery_start_ns = None
        self._gap_start_ns = None

    def update(self, sample: MotionSample) -> FallUpdate:
        if not isinstance(sample, MotionSample):
            raise ValueError("sample debe ser MotionSample")

        if self._session_id is not None and sample.session_id != self._session_id:
            trace = self._candidate_trace(sample.event_ns, "sesion_nueva")
            self.reset()
            self._session_id = sample.session_id
            self._last_event_ns = sample.event_ns
            if sample.posture is not Posture.UNKNOWN:
                self._samples.append(sample)
            return FallUpdate(
                FallStatus.NORMAL, None, "sesion_nueva", candidate_trace=trace
            )

        if self._last_event_ns is not None:
            if sample.event_ns <= self._last_event_ns:
                trace = self._candidate_trace(
                    sample.event_ns, "timestamp_no_monotono"
                )
                self._samples.clear()
                self._clear_candidate()
                self._recovery_start_ns = None
                self._last_event_ns = None
                self._session_id = sample.session_id
                return FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "timestamp_no_monotono",
                    candidate_trace=trace,
                )
            if sample.event_ns - self._last_event_ns > self._max_gap_ns:
                trace = self._candidate_trace(sample.event_ns, "hueco_temporal")
                self._samples.clear()
                self._clear_candidate()
                self._recovery_start_ns = None
                self._last_event_ns = sample.event_ns
                self._session_id = sample.session_id
                if sample.posture is not Posture.UNKNOWN:
                    self._samples.append(sample)
                return FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "hueco_temporal",
                    candidate_trace=trace,
                )

        self._session_id = sample.session_id
        self._last_event_ns = sample.event_ns
        self._gap_start_ns = None
        if sample.posture is Posture.UNKNOWN:
            if (
                not self._latched
                and self._candidate_start_ns is not None
                and self._candidate_unknown_tolerance_ns > 0
            ):
                if self._candidate_unknown_since_ns is None:
                    self._candidate_unknown_since_ns = sample.event_ns
                unknown_duration_ns = (
                    sample.event_ns - self._candidate_unknown_since_ns
                )
                candidate_duration_ns = (
                    sample.event_ns - self._candidate_start_ns
                )
                if (
                    unknown_duration_ns
                    <= self._candidate_unknown_tolerance_ns
                    and candidate_duration_ns <= self._candidate_timeout_ns
                    and not (
                        self._candidate_unknown_expiry_ns > 0
                        and unknown_duration_ns > self._candidate_unknown_expiry_ns
                    )
                ):
                    self._lying_since_ns = None
                    trace = self._candidate_trace(
                        sample.event_ns, "pose_no_fiable"
                    )
                    return FallUpdate(
                        FallStatus.CANDIDATE,
                        None,
                        "pose_no_fiable",
                        candidate_trace=trace,
                    )
            trace = self._candidate_trace(sample.event_ns, "pose_no_fiable")
            self._clear_candidate()
            self._recovery_start_ns = None
            if self._latched:
                return FallUpdate(FallStatus.CONFIRMED, None, "pose_no_fiable")
            return FallUpdate(
                FallStatus.NORMAL,
                None,
                "pose_no_fiable",
                candidate_trace=trace,
            )

        unknown_cleared_trace = None
        if self._candidate_unknown_since_ns is not None:
            unknown_duration_ns = (
                sample.event_ns - self._candidate_unknown_since_ns
            )
            if unknown_duration_ns > self._candidate_unknown_tolerance_ns:
                unknown_cleared_trace = self._candidate_trace(
                    sample.event_ns, "pose_no_fiable"
                )
                self._clear_candidate()
            else:
                self._candidate_unknown_since_ns = None
        if self._latched:
            return self._update_recovery(sample)

        if self._candidate_start_ns is not None:
            if sample.event_ns - self._candidate_start_ns > self._candidate_timeout_ns:
                trace = self._candidate_trace(
                    sample.event_ns, "candidato_caducado"
                )
                self._clear_candidate()
                self._samples.clear()
                self._remember(sample)
                return FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "candidato_caducado",
                    candidate_trace=trace,
                )
            if sample.posture in (Posture.STANDING, Posture.SITTING):
                if self._candidate_recovery_tolerance_ns == 0:
                    trace = self._candidate_trace(
                        sample.event_ns, "recuperacion_observada"
                    )
                    self._clear_candidate()
                    self._remember(sample)
                    return FallUpdate(
                        FallStatus.NORMAL,
                        None,
                        "recuperacion_observada",
                        candidate_trace=trace,
                    )
                if self._candidate_recovery_since_ns is None:
                    self._candidate_recovery_since_ns = sample.event_ns
                recovery_duration_ns = (
                    sample.event_ns - self._candidate_recovery_since_ns
                )
                if recovery_duration_ns > self._candidate_recovery_tolerance_ns:
                    trace = self._candidate_trace(
                        sample.event_ns, "recuperacion_observada"
                    )
                    self._clear_candidate()
                    self._remember(sample)
                    return FallUpdate(
                        FallStatus.NORMAL,
                        None,
                        "recuperacion_observada",
                        candidate_trace=trace,
                    )
                self._lying_since_ns = None
                self._remember(sample)
                trace = self._candidate_trace(
                    sample.event_ns, "candidato_en_curso"
                )
                return FallUpdate(
                    FallStatus.CANDIDATE, None, None, candidate_trace=trace
                )
            self._candidate_recovery_since_ns = None
            if sample.posture is Posture.LYING:
                # S27/F4 accumulation is O(1): count + first/last stamps.
                # Only real LYING samples reach this branch; absences and
                # UNKNOWN samples never add evidence. Resets of
                # _lying_since_ns (unknown/recovery tolerance) do not
                # erase the accumulation; candidate expiry/clear does.
                self._candidate_lying_count += 1
                if self._candidate_lying_first_ns is None:
                    self._candidate_lying_first_ns = sample.event_ns
                self._candidate_lying_last_ns = sample.event_ns
                if self._lying_since_ns is None:
                    self._lying_since_ns = sample.event_ns
                if self._transition_sequence_enabled:
                    should_confirm = (
                        self._candidate_lying_count
                        >= self._transition_min_lying_samples
                        and self._candidate_lying_last_ns
                        - self._candidate_lying_first_ns
                        >= self._transition_min_lying_span_ns
                    )
                else:
                    should_confirm = (
                        sample.event_ns - self._lying_since_ns
                        >= self._effective_lying_confirmation_ns()
                    )
                if should_confirm:
                    onset_ns = self._candidate_onset_ns
                    assert onset_ns is not None
                    trace = self._candidate_trace(sample.event_ns, "confirmado")
                    self._latched = True
                    self._clear_candidate()
                    self._samples.clear()
                    event = FallEvent(
                        event_ns=sample.event_ns,
                        onset_estimate_ns=onset_ns,
                        session_id=sample.session_id,
                    )
                    return FallUpdate(
                        FallStatus.CONFIRMED, event, None, candidate_trace=trace
                    )

        if self._candidate_start_ns is None:
            onset_ns = self._motion_candidate_onset(sample)
            if onset_ns is not None:
                self._candidate_onset_ns = onset_ns
                self._candidate_start_ns = sample.event_ns
                # S27/F3: whether an upright posture was observed in the
                # motion window before this activation (history only; the
                # current sample is remembered afterwards).
                self._candidate_prior_upright_observed = any(
                    previous.posture in (Posture.STANDING, Posture.SITTING)
                    for previous in self._samples
                )
                if sample.posture is Posture.LYING:
                    self._lying_since_ns = sample.event_ns
                    # S27/F4: the activation sample itself starts the
                    # accumulation; it never confirms on its own because
                    # the sequence check runs on later LYING samples.
                    self._candidate_lying_count = 1
                    self._candidate_lying_first_ns = sample.event_ns
                    self._candidate_lying_last_ns = sample.event_ns
                self._remember(sample)
                trace = self._candidate_trace(sample.event_ns, "activado")
                return FallUpdate(
                    FallStatus.CANDIDATE, None, None, candidate_trace=trace
                )

        self._remember(sample)
        if self._candidate_start_ns is not None:
            trace = self._candidate_trace(sample.event_ns, "candidato_en_curso")
            return FallUpdate(
                FallStatus.CANDIDATE, None, None, candidate_trace=trace
            )
        return FallUpdate(
            FallStatus.NORMAL, None, None, candidate_trace=unknown_cleared_trace
        )

    def _motion_candidate_onset(self, current: MotionSample) -> int | None:
        if current.posture not in (Posture.LYING, Posture.SITTING, Posture.STANDING):
            return None
        for previous in reversed(self._samples):
            duration_ns = current.event_ns - previous.event_ns
            if duration_ns > self._max_motion_window_ns:
                break
            if not self._min_motion_window_ns <= duration_ns <= self._max_motion_window_ns:
                continue
            if previous.posture in (Posture.STANDING, Posture.SITTING):
                scale = previous.person_height_px
                duration_s = duration_ns / 1_000_000_000
                descent_ratio = (current.hip_y - previous.hip_y) / scale
                shoulder_speed_ratio = (
                    (current.shoulder_y - previous.shoulder_y) / scale / duration_s
                )
                rotation_deg = current.trunk_angle_deg - previous.trunk_angle_deg
                compression_ratio = 1.0 - current.person_height_px / scale
                vertical_motion = (
                    descent_ratio >= self._min_descent_ratio
                    and shoulder_speed_ratio
                    >= self._min_shoulder_speed_ratio_per_s
                    if self._motion_activation_mode == "paired_vertical"
                    else (
                        descent_ratio >= self._min_descent_ratio
                        or shoulder_speed_ratio
                        >= self._min_shoulder_speed_ratio_per_s
                    )
                )
                posture_cue = (
                    rotation_deg >= self._min_trunk_rotation_deg
                    or compression_ratio >= self._min_compression_ratio
                )
                if vertical_motion and (posture_cue or not self._require_posture_cue):
                    self._trace_activation_source = self._motion_activation_mode
                    self._trace_descent_ratio = descent_ratio
                    self._trace_shoulder_speed_ratio = shoulder_speed_ratio
                    self._trace_trunk_rotation_deg = rotation_deg
                    self._trace_compression_ratio = compression_ratio
                    self._trace_descent_fired = (
                        descent_ratio >= self._min_descent_ratio
                    )
                    self._trace_shoulder_speed_fired = (
                        shoulder_speed_ratio
                        >= self._min_shoulder_speed_ratio_per_s
                    )
                    self._trace_trunk_rotation_fired = (
                        rotation_deg >= self._min_trunk_rotation_deg
                    )
                    self._trace_compression_fired = (
                        compression_ratio >= self._min_compression_ratio
                    )
                    self._trace_posture_cue_fired = posture_cue
                    return previous.event_ns
            elif (
                self._recumbent_activation_enabled
                and previous.posture is Posture.LYING
                and current.posture is Posture.LYING
            ):
                # A fall that starts already recumbent (for example from a bed)
                # has no upright sample to compare against. Normalize the hip
                # descent by torso length, which stays roughly constant with
                # posture, so a real drop to a lower surface is distinguishable
                # from small movements while lying down.
                scale = max(previous.torso_length_px, current.torso_length_px)
                descent_ratio = (current.hip_y - previous.hip_y) / scale
                if descent_ratio >= self._recumbent_min_descent_ratio:
                    self._trace_activation_source = "recumbent"
                    self._trace_descent_ratio = descent_ratio
                    self._trace_shoulder_speed_ratio = None
                    self._trace_trunk_rotation_deg = None
                    self._trace_compression_ratio = None
                    self._trace_descent_fired = None
                    self._trace_shoulder_speed_fired = None
                    self._trace_trunk_rotation_fired = None
                    self._trace_compression_fired = None
                    self._trace_posture_cue_fired = None
                    return previous.event_ns
        return None

    def _effective_lying_confirmation_ns(self) -> int:
        """Base confirmation, plus the S27/F3 conditional extra when active.

        The extra applies only when the flag is on and the candidate's
        activation source is recumbent (if that condition is selected)
        and/or no upright sample preceded the activation in the motion
        window (if that condition is selected). Off by default.
        """
        if (
            self._conditional_confirmation_enabled
            and self._conditional_confirmation_extra_ns > 0
        ):
            if (
                self._conditional_confirmation_on_recumbent
                and self._trace_activation_source == "recumbent"
            ) or (
                self._conditional_confirmation_on_no_prior_upright
                and not self._candidate_prior_upright_observed
            ):
                return (
                    self._lying_confirmation_ns
                    + self._conditional_confirmation_extra_ns
                )
        return self._lying_confirmation_ns

    def _update_recovery(self, sample: MotionSample) -> FallUpdate:
        if sample.posture not in (Posture.STANDING, Posture.SITTING):
            self._recovery_start_ns = None
            self._remember(sample)
            return FallUpdate(FallStatus.CONFIRMED, None, "recuperacion_no_observada")
        if self._recovery_start_ns is None:
            self._recovery_start_ns = sample.event_ns
            return FallUpdate(FallStatus.CONFIRMED, None, "rearme_pendiente")
        if sample.event_ns - self._recovery_start_ns < self._recovery_ns:
            return FallUpdate(FallStatus.CONFIRMED, None, "rearme_pendiente")
        self._latched = False
        self._recovery_start_ns = None
        self._samples.clear()
        self._remember(sample)
        return FallUpdate(FallStatus.NORMAL, None, "rearme_observado")

    def _remember(self, sample: MotionSample) -> None:
        self._samples.append(sample)
        cutoff = sample.event_ns - self._max_motion_window_ns
        while self._samples and self._samples[0].event_ns < cutoff:
            self._samples.popleft()

    def _candidate_trace(
        self, event_ns: int, outcome: str
    ) -> CandidateTrace | None:
        if self._candidate_onset_ns is None and self._candidate_start_ns is None:
            return None
        upright_times = [
            s.event_ns for s in self._samples
            if s.posture in (Posture.STANDING, Posture.SITTING)
        ]
        since_upright_ns = (
            event_ns - max(upright_times)
            if upright_times and event_ns >= max(upright_times)
            else None
        )
        return CandidateTrace(
            activation_source=self._trace_activation_source,
            onset_ns=self._candidate_onset_ns,
            candidate_start_ns=self._candidate_start_ns,
            lying_since_ns=self._lying_since_ns,
            event_ns=event_ns,
            candidate_elapsed_ns=(
                event_ns - self._candidate_start_ns
                if self._candidate_start_ns is not None
                else None
            ),
            descent_ratio=self._trace_descent_ratio,
            shoulder_speed_ratio=self._trace_shoulder_speed_ratio,
            trunk_rotation_deg=self._trace_trunk_rotation_deg,
            compression_ratio=self._trace_compression_ratio,
            descent_fired=self._trace_descent_fired,
            shoulder_speed_fired=self._trace_shoulder_speed_fired,
            trunk_rotation_fired=self._trace_trunk_rotation_fired,
            compression_fired=self._trace_compression_fired,
            posture_cue_fired=self._trace_posture_cue_fired,
            min_descent_ratio=self._min_descent_ratio,
            min_shoulder_speed_ratio_per_s=self._min_shoulder_speed_ratio_per_s,
            min_trunk_rotation_deg=self._min_trunk_rotation_deg,
            min_compression_ratio=self._min_compression_ratio,
            recumbent_min_descent_ratio=self._recumbent_min_descent_ratio,
            require_posture_cue=self._require_posture_cue,
            pose_gap_start_ns=self._gap_start_ns,
            prior_upright_observed=self._candidate_prior_upright_observed,
            since_upright_ns=since_upright_ns,
            lying_continuity_ns=(
                event_ns - self._lying_since_ns
                if self._lying_since_ns is not None and event_ns >= self._lying_since_ns
                else None
            ),
            candidate_outcome=outcome,
        )

    def _clear_candidate(self) -> None:
        self._candidate_onset_ns = None
        self._candidate_start_ns = None
        self._candidate_unknown_since_ns = None
        self._candidate_recovery_since_ns = None
        self._lying_since_ns = None
        self._candidate_prior_upright_observed = False
        self._candidate_lying_count = 0
        self._candidate_lying_first_ns = None
        self._candidate_lying_last_ns = None
        self._trace_activation_source = None
        self._trace_descent_ratio = None
        self._trace_shoulder_speed_ratio = None
        self._trace_trunk_rotation_deg = None
        self._trace_compression_ratio = None
        self._trace_descent_fired = None
        self._trace_shoulder_speed_fired = None
        self._trace_trunk_rotation_fired = None
        self._trace_compression_fired = None
        self._trace_posture_cue_fired = None
