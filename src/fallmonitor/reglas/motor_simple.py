"""Motor simple experimental: nucleo de episodio minimo y una sola verdad.

Alternativa estructural al motor acumulativo (congelado en el tag
motor-acumulativo-v1). Reutiliza observacion (YOLO), tracking multi,
clasificador de postura y estabilizador; la decision de caida es una
maquina pequena por track:

    NORMAL -> CANDIDATE -> CONFIRMED -> (recuperacion) -> NORMAL

Invariantes: la postura que gobierna el episodio es la ESTABILIZADA;
UNKNOWN/ausencia pausa (gap unico) y nunca confirma ni recupera; un
cambio de ID cercano en tiempo/espacio hereda el episodio (I5); LYING
sin transicion ni descenso recumbente nunca confirma por si solo.
"""

from collections import deque
from dataclasses import dataclass, field, replace
from typing import Sequence

from fallmonitor.contracts import Detection
from fallmonitor.reglas.agrupacion_duplicadas import agrupar_duplicadas
from fallmonitor.reglas.filtro_estatico import FiltroEstaticoPistas
from fallmonitor.reglas.clasificador_postura import (
    Posture,
    PostureResult,
    classify_posture,
)
from fallmonitor.reglas.configuracion import ShadowRuleSettings
from fallmonitor.reglas.seguimiento_postura import (
    MultiPersonTracker,
    PostureStabilizer,
    StabilizedPosture,
    TrackingResult,
    _bbox_area,
)
from fallmonitor.reglas.tipos_evento import (
    CandidateTrace,
    FallEvent,
    FallStatus,
    FallUpdate,
    ShadowRuleUpdate,
    TrackRuleUpdate,
)

_FALL_RANK = {
    FallStatus.NORMAL: 0,
    FallStatus.CANDIDATE: 1,
    FallStatus.CONFIRMED: 2,
}


@dataclass
class _SimpleContext:
    stabilizer: PostureStabilizer
    session_id: str | None = None
    state: str = "NORMAL"
    candidate_start_ns: int | None = None
    onset_ns: int | None = None
    source: str | None = None
    descent_ratio: float | None = None
    shoulder_speed: float | None = None
    lying_since_ns: int | None = None
    lying_accum_ns: int = 0
    prev_step_ns: int | None = None
    prev_was_evidence: bool = False
    prev_was_agreement: bool = False
    recovery_start_ns: int | None = None
    recovery_accum_ns: int = 0
    upright_hist: deque = field(default_factory=deque)
    lying_hist: deque = field(default_factory=deque)
    last_usable_ns: int | None = None
    last_bbox: tuple[float, float, float, float] | None = None

    def reset_episode(self) -> None:
        self.state = "NORMAL"
        self.candidate_start_ns = None
        self.onset_ns = None
        self.source = None
        self.descent_ratio = None
        self.shoulder_speed = None
        self.lying_since_ns = None
        self.lying_accum_ns = 0
        self.recovery_start_ns = None
        self.recovery_accum_ns = 0


@dataclass
class _SittingVetoPending:
    """Evento confirmado retenido a la espera del veto de sentado.

    Al confirmar con la rodilla flexionada, el evento no se emite en
    el acto: se retiene hasta ``sitting_veto_window_ns`` para ver si
    la persona queda sentada de forma sostenida sin apenas tiempo
    tumbado (sentarse voluntario) o si, por el contrario, permanece
    tumbada y el evento se emite diferido.
    """

    event: FallEvent
    trace: CandidateTrace | None
    origin_ev_ns: int
    knee_min_deg: float
    prev_ev_ns: int
    prev_posture: Posture | None
    last_detection: Detection
    last_continuous: bool
    last_hits: int
    last_raw: PostureResult | None
    last_stabilized: StabilizedPosture
    sitting_run_ns: int = 0
    sitting_best_ns: int = 0
    lying_run_ns: int = 0
    lying_best_ns: int = 0


@dataclass(frozen=True)
class _Features:
    hip_y: float
    shoulder_y: float
    height: float
    torso: float


def _extract_features(result: PostureResult) -> _Features | None:
    sides = [
        side
        for side in (result.features.left, result.features.right)
        if side.shoulder is not None
        and side.hip is not None
        and side.trunk_angle_deg is not None
        and side.torso_length_px is not None
    ]
    height = result.features.bbox_height_px
    if not sides or height is None or height <= 0:
        return None
    return _Features(
        hip_y=sum(s.hip[1] for s in sides) / len(sides),
        shoulder_y=sum(s.shoulder[1] for s in sides) / len(sides),
        height=height,
        torso=sum(s.torso_length_px for s in sides) / len(sides),
    )


class SimpleRuleEngine:
    """Motor mínimo de episodios de caída sobre la capa compartida de observaciones."""

    def __init__(
        self,
        *,
        settings: ShadowRuleSettings | None = None,
        confidence_threshold: float | None = None,
    ) -> None:
        active = settings or ShadowRuleSettings()
        if confidence_threshold is not None:
            active = replace(
                active,
                posture=replace(
                    active.posture,
                    keypoint_confidence_threshold=confidence_threshold,
                ),
            )
        self._settings = active
        self._kp_threshold = active.posture.keypoint_confidence_threshold
        self._confidence_threshold = self._kp_threshold
        self._tracker = MultiPersonTracker(
            settings=active.tracking,
            keypoint_confidence_threshold=self._kp_threshold,
        )
        self._contexts: dict[int, _SimpleContext] = {}
        self._graveyard: dict[int, tuple[int, _SimpleContext]] = {}
        self._graveyard_session = None
        _tr = active.tracking
        self._filtro = FiltroEstaticoPistas(
            enabled=bool(_tr.static_filter_enabled),
            min_dur_ns=int(_tr.static_filter_min_dur_ns),
            max_range_rel=float(_tr.static_filter_max_range_rel),
            max_det_mean=float(_tr.static_filter_max_det_mean),
            max_aspect=float(_tr.static_filter_max_aspect),
        )
        self._admitidas: tuple = ()
        self._visibles: tuple = ()
        self._filtro_session: str | None = None
        self._veto_pending: dict[int, _SittingVetoPending] = {}
        self._veto_suppressed: set[int] = set()
        self._veto_session: str | None = None

    @property
    def filtro_activo(self) -> bool:
        """True si el filtro anti-fantasmas está activo ahora."""
        return self._filtro.activo

    @property
    def detecciones_admitidas(self) -> tuple:
        """Detecciones del ultimo frame admitidas por el filtro estatico."""
        return self._admitidas

    @property
    def detecciones_visibles(self) -> tuple:
        """Detecciones dibujables (las sospechosas aun no se dibujan)."""
        return self._visibles

    def resumen_filtro(self, track_id: int, event_ns: int) -> dict | None:
        """Stats del filtro anti-fantasmas de un track, para diagnostico."""
        return self._filtro.resumen(track_id, event_ns)

    def reset(self) -> None:
        """Reinicia el motor a su estado inicial."""
        self._tracker.reset()
        self._contexts.clear()
        self._graveyard.clear()
        self._graveyard_session = None
        self._filtro.reset()
        self._admitidas = ()
        self._visibles = ()
        self._filtro_session = None
        self._veto_pending.clear()
        self._veto_suppressed.clear()
        self._veto_session = None

    def interrupt(self, reason: str) -> ShadowRuleUpdate:
        """Interrumpe la candidatura activa y devuelve la actualización con el motivo."""
        self.reset()
        return ShadowRuleUpdate(
            TrackingResult(None, False, reason),
            None,
            StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason),
            FallUpdate(FallStatus.NORMAL, None, reason),
        )

    # -- herencia episódica -------------------------------------------
    def _inherit(
        self, bbox: tuple[float, float, float, float], *, event_ns: int
    ) -> _SimpleContext | None:
        settings = self._settings.tracking
        if not settings.episode_inheritance_enabled:
            return None
        window = settings.episode_inheritance_window_ns
        rel_max = settings.fall_dedup_max_center_dist_rel
        best_id: int | None = None
        best_rel = rel_max
        for old_id, (detached_ns, ctx) in list(self._graveyard.items()):
            if event_ns - detached_ns > window:
                del self._graveyard[old_id]
                continue
            dist_rel = self._match_rel(bbox, ctx.last_bbox)
            if dist_rel is not None and dist_rel <= best_rel:
                best_rel = dist_rel
                best_id = old_id
        if best_id is None:
            return None
        return self._graveyard.pop(best_id)[1]

    @staticmethod
    def _match_rel(bbox, last) -> float | None:
        """Center distance rel. if same-person plausible, else None."""
        if last is None:
            return None
        height_new = bbox[3] - bbox[1]
        height_old = last[3] - last[1]
        # Sin identidad por mera proximidad: tambien debe ser
        # plausible la misma persona (altura comparable).
        if min(height_new, height_old) / max(height_new, height_old, 1e-6) < 0.5:
            return None
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        last_cx = (last[0] + last[2]) / 2
        last_cy = (last[1] + last[3]) / 2
        scale = max(height_new, height_old, 1e-6)
        return ((cx - last_cx) ** 2 + (cy - last_cy) ** 2) ** 0.5 / scale

    def _inherit_stale(
        self,
        bbox,
        *,
        event_ns: int,
        observed_ids: frozenset[int],
    ) -> _SimpleContext | None:
        """Adopta un contexto aún no caducado cuyo track no fue observado."""
        settings = self._settings.tracking
        if not settings.episode_inheritance_enabled:
            return None
        window = settings.episode_inheritance_window_ns
        rel_max = settings.fall_dedup_max_center_dist_rel
        best_id: int | None = None
        best_rel = rel_max
        for old_id, ctx in list(self._contexts.items()):
            if old_id in observed_ids or ctx.prev_step_ns is None:
                continue
            if event_ns - ctx.prev_step_ns > window:
                continue
            dist_rel = self._match_rel(bbox, ctx.last_bbox)
            if dist_rel is not None and dist_rel <= best_rel:
                best_rel = dist_rel
                best_id = old_id
        if best_id is None:
            return None
        return self._contexts.pop(best_id)

    # -- máquina de episodio -------------------------------------------------
    def _trace(
        self,
        ctx: _SimpleContext,
        *,
        event_ns: int,
        outcome: str,
    ) -> CandidateTrace:
        fall = self._settings.fall
        return CandidateTrace(
            activation_source=ctx.source,
            onset_ns=ctx.onset_ns,
            candidate_start_ns=ctx.candidate_start_ns,
            lying_since_ns=ctx.lying_since_ns,
            event_ns=event_ns,
            candidate_elapsed_ns=(
                event_ns - ctx.candidate_start_ns
                if ctx.candidate_start_ns is not None
                else None
            ),
            descent_ratio=ctx.descent_ratio,
            shoulder_speed_ratio=ctx.shoulder_speed,
            min_descent_ratio=fall.min_descent_ratio,
            min_shoulder_speed_ratio_per_s=fall.min_shoulder_speed_ratio_per_s,
            min_trunk_rotation_deg=fall.min_trunk_rotation_deg,
            min_compression_ratio=fall.min_compression_ratio,
            recumbent_min_descent_ratio=fall.recumbent_min_descent_ratio,
            require_posture_cue=fall.require_posture_cue,
            prior_upright_observed=bool(ctx.upright_hist),
            lying_continuity_ns=(
                event_ns - ctx.lying_since_ns
                if ctx.lying_since_ns is not None
                else None
            ),
            candidate_outcome=outcome,
        )

    def _confirm_if_ready(
        self,
        ctx: _SimpleContext,
        governing: Posture,
        raw_posture: Posture,
        feats: _Features,
        *,
        event_ns: int,
        session_id: str,
        dt_prev_ns: int,
        prev_was_evidence: bool,
    ) -> FallUpdate | None:
        """Acumula evidencia FRESH de LYING cruda; confirma al alcanzar el umbral.

        Solo las observaciones nuevas de LYING cruda acreditan tiempo: un LYING
        estabilizado recordado con raw UNKNOWN pausa (nunca acredita), y
        solo los fotogramas consecutivos de evidencia suman su dt (limitado por el hueco).
        """
        if ctx.state != "CANDIDATE" or raw_posture is not Posture.LYING:
            return None
        fall = self._settings.fall
        gap_ns = self._settings.tracking.max_gap_ns
        if ctx.lying_since_ns is None:
            ctx.lying_since_ns = event_ns
        if prev_was_evidence and dt_prev_ns <= gap_ns:
            ctx.lying_accum_ns += dt_prev_ns
        if ctx.lying_accum_ns < fall.lying_confirmation_ns:
            return None
        ctx.state = "CONFIRMED"
        trace = self._trace(ctx, event_ns=event_ns, outcome="confirmado")
        self._remember_refs(ctx, raw_posture, feats, event_ns)
        return FallUpdate(
            FallStatus.CONFIRMED,
            FallEvent(
                event_ns=event_ns,
                onset_estimate_ns=ctx.onset_ns or event_ns,
                session_id=session_id,
            ),
            None,
            candidate_trace=trace,
        )

    def _try_activate(
        self,
        ctx: _SimpleContext,
        governing: Posture,
        raw_posture: Posture,
        feats: _Features,
        event_ns: int,
    ) -> bool:
        """Búsqueda del inicio por movimiento/posición tumbada sobre los historiales de ventana.

        La transición requiere una postura gobernante conocida; la ruta
        tumbada se apoya en la evidencia LYING cruda para que las caídas que empiezan (o
        se ven por primera vez) ya tumbadas bajo una estabilización UNKNOWN
        puedan activarse igualmente (chute05 en vivo: caída de borde, track
        dominado por raw UNKNOWN).
        """
        fall = self._settings.fall
        source: str | None = None
        descent: float | None = None
        speed: float | None = None
        onset: int | None = None
        if governing in (Posture.LYING, Posture.SITTING, Posture.STANDING):
            for ref_ns, ref_hip, ref_shoulder, ref_height, ref_posture in reversed(
                ctx.upright_hist
            ):
                dt_ns = event_ns - ref_ns
                if dt_ns > fall.max_motion_window_ns:
                    break
                if dt_ns < fall.min_motion_window_ns:
                    continue
                cand_descent = (feats.hip_y - ref_hip) / ref_height
                cand_speed = (
                    (feats.shoulder_y - ref_shoulder) / ref_height
                ) / (dt_ns / 1e9)
                # Desde SENTADO se exigen ambas senales: reclinarse en una
                # cama baja el hombro sin descenso de cadera (FP voluntario);
                # caer desde una silla cumple ambas. Desde de pie, cualquiera.
                if ref_posture is Posture.SITTING:
                    _ok = (
                        cand_descent >= fall.min_descent_ratio
                        and cand_speed >= fall.min_shoulder_speed_ratio_per_s
                    )
                else:
                    _ok = (
                        cand_descent >= fall.min_descent_ratio
                        or cand_speed >= fall.min_shoulder_speed_ratio_per_s
                    )
                if _ok:
                    source = "transicion_vertical"
                    descent = cand_descent
                    speed = cand_speed
                    onset = ref_ns
                    break
        if source is None and raw_posture is Posture.LYING:
            for ref_ns, ref_hip, ref_torso in reversed(ctx.lying_hist):
                dt_ns = event_ns - ref_ns
                if dt_ns > fall.max_motion_window_ns:
                    break
                if dt_ns < fall.min_motion_window_ns:
                    continue
                scale = max(feats.torso, ref_torso, 1e-6)
                cand_descent = (feats.hip_y - ref_hip) / scale
                if cand_descent >= fall.recumbent_min_descent_ratio:
                    source = "recumbente"
                    descent = cand_descent
                    onset = ref_ns
                    speed = None
                    break
        if source is None:
            return False
        ctx.state = "CANDIDATE"
        ctx.candidate_start_ns = event_ns
        ctx.onset_ns = onset
        ctx.source = source
        ctx.descent_ratio = descent
        ctx.shoulder_speed = speed
        ctx.lying_since_ns = event_ns if governing is Posture.LYING else None
        ctx.recovery_start_ns = None
        return True

    def _step(
        self,
        ctx: _SimpleContext,
        governing: Posture,
        feats: _Features | None,
        *,
        event_ns: int,
        session_id: str,
        raw_posture: Posture,
    ) -> FallUpdate:
        """Un paso del detector sobre el contexto del track: candidata, confirmación y veto de sentado."""
        fall = self._settings.fall
        gap_ns = self._settings.tracking.max_gap_ns
        upright = governing in (Posture.STANDING, Posture.SITTING)
        # Contabilidad consecutiva: el dt solo acredita si el frame
        # anterior procesable ya era evidencia/acuerdo; UNKNOWN y las
        # ausencias nunca aportan tiempo (principio FloorTimer).
        evidence_now = feats is not None and raw_posture is Posture.LYING
        agreement_now = (
            feats is not None
            and upright
            and raw_posture in (Posture.STANDING, Posture.SITTING)
        )
        dt_prev_ns = (
            event_ns - ctx.prev_step_ns if ctx.prev_step_ns is not None else 0
        )
        prev_was_evidence = ctx.prev_was_evidence
        prev_was_agreement = ctx.prev_was_agreement
        ctx.prev_step_ns = event_ns
        ctx.prev_was_evidence = evidence_now
        ctx.prev_was_agreement = agreement_now

        if ctx.state == "CONFIRMED":
            if governing is Posture.UNKNOWN or feats is None:
                return FallUpdate(
                    FallStatus.CONFIRMED, None, "recuperacion_no_observada"
                )
            if upright and raw_posture in (Posture.STANDING, Posture.SITTING):
                # Recuperacion solo con acuerdo sostenido raw+estabilizada.
                if prev_was_agreement and dt_prev_ns <= gap_ns:
                    ctx.recovery_accum_ns += dt_prev_ns
                if ctx.recovery_accum_ns >= fall.recovery_ns:
                    ctx.reset_episode()
                    return FallUpdate(FallStatus.NORMAL, None, "rearme_observado")
                return FallUpdate(FallStatus.CONFIRMED, None, "rearme_pendiente")
            if raw_posture is Posture.LYING or governing is Posture.LYING:
                ctx.recovery_accum_ns = 0
            return FallUpdate(
                FallStatus.CONFIRMED, None, "recuperacion_no_observada"
            )

        if governing is Posture.UNKNOWN or feats is None:
            if (
                ctx.state == "CANDIDATE"
                and ctx.candidate_start_ns is not None
                and event_ns - ctx.candidate_start_ns > fall.candidate_timeout_ns
            ):
                trace = self._trace(
                    ctx, event_ns=event_ns, outcome="candidato_caducado"
                )
                ctx.reset_episode()
                return FallUpdate(
                    FallStatus.NORMAL,
                    None,
                    "candidato_caducado",
                    candidate_trace=trace,
                )
            # UNKNOWN pausa la candidata, no la resetea: caduca solo por
            # candidate_timeout. Resetearla por huecos de pose perdía caídas
            # a más de un tramo (Office_8).
            if feats is not None:
                if ctx.state == "NORMAL":
                    self._try_activate(
                        ctx, governing, raw_posture, feats, event_ns
                    )
                confirmado = self._confirm_if_ready(
                    ctx,
                    governing,
                    raw_posture,
                    feats,
                    event_ns=event_ns,
                    session_id=session_id,
                    dt_prev_ns=dt_prev_ns,
                    prev_was_evidence=prev_was_evidence,
                )
                if confirmado is not None:
                    return confirmado
                self._remember_refs(ctx, raw_posture, feats, event_ns)
            status = (
                FallStatus.CANDIDATE
                if ctx.state == "CANDIDATE"
                else FallStatus.NORMAL
            )
            return FallUpdate(status, None, "pose_no_fiable")

        ctx.last_usable_ns = event_ns

        if ctx.state == "NORMAL" and not self._try_activate(
            ctx, governing, raw_posture, feats, event_ns
        ):
            self._remember_refs(ctx, raw_posture, feats, event_ns)
            return FallUpdate(FallStatus.NORMAL, None, None)

        # CANDIDATE (recién activada o en curso)
        if (
            ctx.candidate_start_ns is not None
            and event_ns - ctx.candidate_start_ns > fall.candidate_timeout_ns
        ):
            trace = self._trace(ctx, event_ns=event_ns, outcome="candidato_caducado")
            ctx.reset_episode()
            self._remember_refs(ctx, raw_posture, feats, event_ns)
            return FallUpdate(
                FallStatus.NORMAL, None, "candidato_caducado", candidate_trace=trace
            )
        if upright:
            confirmado = self._confirm_if_ready(
                ctx,
                governing,
                raw_posture,
                feats,
                event_ns=event_ns,
                session_id=session_id,
                dt_prev_ns=dt_prev_ns,
                prev_was_evidence=prev_was_evidence,
            )
            if confirmado is not None:
                return confirmado
            if raw_posture in (Posture.STANDING, Posture.SITTING):
                # Cancelacion solo con vertical sostenida y en acuerdo
                # raw+estabilizada (durante un descenso real la cruda ya
                # es LYING y no debe cancelar la candidata).
                if prev_was_agreement and dt_prev_ns <= gap_ns:
                    ctx.recovery_accum_ns += dt_prev_ns
                if (
                    ctx.recovery_accum_ns
                    > fall.candidate_recovery_tolerance_ns
                ):
                    trace = self._trace(
                        ctx, event_ns=event_ns, outcome="recuperacion_observada"
                    )
                    ctx.reset_episode()
                    self._remember_refs(
                        ctx, raw_posture, feats, event_ns
                    )
                    return FallUpdate(
                        FallStatus.NORMAL,
                        None,
                        "recuperacion_observada",
                        candidate_trace=trace,
                    )
            elif raw_posture is Posture.LYING:
                ctx.recovery_accum_ns = 0
            self._remember_refs(ctx, raw_posture, feats, event_ns)
            return FallUpdate(FallStatus.CANDIDATE, None, None)
        ctx.recovery_start_ns = None
        ctx.recovery_accum_ns = 0
        confirmado = self._confirm_if_ready(
            ctx,
            governing,
            raw_posture,
            feats,
            event_ns=event_ns,
            session_id=session_id,
            dt_prev_ns=dt_prev_ns,
            prev_was_evidence=prev_was_evidence,
        )
        if confirmado is not None:
            return confirmado
        self._remember_refs(ctx, raw_posture, feats, event_ns)
        return FallUpdate(FallStatus.CANDIDATE, None, None)

    def _remember_refs(
        self,
        ctx: _SimpleContext,
        raw_posture: Posture,
        feats: _Features,
        event_ns: int,
    ) -> None:
        # Historial por postura CRUDA: con gobernanza estabilizada en
        # lag, la muestra ya tumbada no debe contaminar el historial
        # erguido ni al reves; la clave de cada historial es la cruda.
        max_window = self._settings.fall.max_motion_window_ns
        if raw_posture in (Posture.STANDING, Posture.SITTING):
            ctx.upright_hist.append(
                (event_ns, feats.hip_y, feats.shoulder_y, feats.height, raw_posture)
            )
        elif raw_posture is Posture.LYING:
            ctx.lying_hist.append((event_ns, feats.hip_y, feats.torso))
        for hist in (ctx.upright_hist, ctx.lying_hist):
            while hist and event_ns - hist[0][0] > max_window:
                hist.popleft()

    # -- veto de sentado -------------------------------------------------------
    @staticmethod
    def _knee_min_deg(raw: PostureResult | None) -> float | None:
        if raw is None:
            return None
        vals = [
            side.knee_angle_deg
            for side in (raw.features.left, raw.features.right)
            if side.knee_angle_deg is not None
        ]
        return min(vals) if vals else None

    def _apply_sitting_veto(
        self,
        track: TrackRuleUpdate,
        *,
        event_ns: int,
        session_id: str,
    ) -> TrackRuleUpdate:
        """Retiene un evento confirmado si acaba en sentado sostenido.

        Solo entra en pendiente una confirmacion con la rodilla
        flexionada. Si en la ventana siguiente la postura estabilizada
        acumula sentado sostenido sin apenas tiempo tumbado, el evento
        se cancela (sentarse voluntario); si no, se emite diferido al
        cumplirse la ventana. Sin el veto activado, no toca nada.
        """
        if session_id != self._veto_session:
            self._veto_pending.clear()
            self._veto_suppressed.clear()
            self._veto_session = session_id
        fall = self._settings.fall
        if not fall.sitting_veto_enabled:
            return track
        posture = track.stabilized_posture.posture
        pend = self._veto_pending.get(track.track_id)
        if pend is not None:
            pend.last_detection = track.detection
            pend.last_continuous = track.continuous
            pend.last_hits = track.hits
            pend.last_raw = track.raw_posture
            pend.last_stabilized = track.stabilized_posture
            dt_ns = event_ns - pend.prev_ev_ns
            if posture == pend.prev_posture and 0 < dt_ns <= 350_000_000:
                if posture is Posture.SITTING:
                    pend.sitting_run_ns += dt_ns
                    pend.sitting_best_ns = max(
                        pend.sitting_best_ns, pend.sitting_run_ns
                    )
                elif posture is Posture.LYING:
                    pend.lying_run_ns += dt_ns
                    pend.lying_best_ns = max(
                        pend.lying_best_ns, pend.lying_run_ns
                    )
            else:
                if posture is not Posture.SITTING:
                    pend.sitting_run_ns = 0
                if posture is not Posture.LYING:
                    pend.lying_run_ns = 0
            pend.prev_ev_ns = event_ns
            pend.prev_posture = posture
            trace_veto = (
                replace(pend.trace, candidate_outcome="veto_sentado")
                if pend.trace is not None
                else None
            )
            if (
                pend.sitting_best_ns >= fall.sitting_veto_min_sitting_ns
                and pend.lying_best_ns <= fall.sitting_veto_max_lying_ns
                and event_ns - pend.origin_ev_ns <= fall.sitting_veto_window_ns
            ):
                del self._veto_pending[track.track_id]
                self._veto_suppressed.add(track.track_id)
                return replace(
                    track,
                    fall=FallUpdate(
                        FallStatus.NORMAL, None, "veto_sentado", trace_veto
                    ),
                )
            if (
                event_ns - pend.origin_ev_ns >= fall.sitting_veto_window_ns
                or pend.lying_best_ns > fall.sitting_veto_max_lying_ns
            ):
                # Al superar el maximo tumbado el veto ya es imposible:
                # se emite en el acto sin esperar a que venza la ventana.
                del self._veto_pending[track.track_id]
                return replace(
                    track,
                    fall=FallUpdate(
                        FallStatus.CONFIRMED, pend.event, None, pend.trace
                    ),
                )
            trace_pend = (
                replace(pend.trace, candidate_outcome="veto_sentado_pendiente")
                if pend.trace is not None
                else None
            )
            return replace(
                track,
                fall=FallUpdate(
                    FallStatus.CANDIDATE,
                    None,
                    "veto_sentado_pendiente",
                    trace_pend,
                ),
            )
        if track.track_id in self._veto_suppressed:
            if track.fall.status is FallStatus.NORMAL:
                self._veto_suppressed.discard(track.track_id)
                return track
            trace_veto = (
                replace(
                    track.fall.candidate_trace, candidate_outcome="veto_sentado"
                )
                if track.fall.candidate_trace is not None
                else None
            )
            return replace(
                track,
                fall=FallUpdate(FallStatus.NORMAL, None, "veto_sentado", trace_veto),
            )
        if track.fall.event is not None:
            knee = self._knee_min_deg(track.raw_posture)
            if knee is not None and knee <= fall.sitting_veto_max_knee_deg:
                self._veto_pending[track.track_id] = _SittingVetoPending(
                    event=track.fall.event,
                    trace=track.fall.candidate_trace,
                    origin_ev_ns=event_ns,
                    knee_min_deg=knee,
                    prev_ev_ns=event_ns,
                    prev_posture=posture,
                    last_detection=track.detection,
                    last_continuous=track.continuous,
                    last_hits=track.hits,
                    last_raw=track.raw_posture,
                    last_stabilized=track.stabilized_posture,
                )
                trace_pend = (
                    replace(
                        track.fall.candidate_trace,
                        candidate_outcome="veto_sentado_pendiente",
                    )
                    if track.fall.candidate_trace is not None
                    else None
                )
                return replace(
                    track,
                    fall=FallUpdate(
                        FallStatus.CANDIDATE,
                        None,
                        "veto_sentado_pendiente",
                        trace_pend,
                    ),
                )
        return track

    def flush_sitting_veto(self) -> tuple[TrackRuleUpdate, ...]:
        """Emite los eventos retenidos no cancelados al cerrar la secuencia.

        En vivo el stream continua y el pendiente se emite al cumplirse
        la ventana; en clips finitos hace falta este cierre para no
        censurar detecciones validas que aun no han vencido.
        """
        fall = self._settings.fall
        if not fall.sitting_veto_enabled or not self._veto_pending:
            return ()
        flushed: list[TrackRuleUpdate] = []
        for track_id, pend in list(self._veto_pending.items()):
            del self._veto_pending[track_id]
            if (
                pend.sitting_best_ns >= fall.sitting_veto_min_sitting_ns
                and pend.lying_best_ns <= fall.sitting_veto_max_lying_ns
            ):
                self._veto_suppressed.add(track_id)
                continue
            flushed.append(
                TrackRuleUpdate(
                    track_id=track_id,
                    detection=pend.last_detection,
                    continuous=pend.last_continuous,
                    hits=pend.last_hits,
                    raw_posture=pend.last_raw,
                    stabilized_posture=pend.last_stabilized,
                    fall=FallUpdate(
                        FallStatus.CONFIRMED, pend.event, None, pend.trace
                    ),
                )
            )
        return tuple(flushed)

    # -- update principal ------------------------------------------------------
    def update(
        self,
        detections: Sequence[Detection],
        *,
        event_ns: int,
        session_id: str,
    ) -> ShadowRuleUpdate:
        """Procesa las detecciones del fotograma y devuelve las actualizaciones del motor."""
        settings = self._settings
        if settings.tracking.duplicate_grouping_enabled:
            detections = agrupar_duplicadas(
                detections,
                iou_min=settings.tracking.duplicate_grouping_iou_min,
                dist_max=settings.tracking.duplicate_grouping_max_kp_dist,
                min_common=settings.tracking.duplicate_grouping_min_common,
            )
        observations = self._tracker.update(
            detections, event_ns=event_ns, session_id=session_id
        )
        # Filtro estatico opt-in (fantasmas): las observaciones suprimidas
        # no crean contexto ni llegan a tracks/permanencia; las visibles
        # son las dibujables (una sospechosa joven aun se procesa).
        if session_id != self._filtro_session:
            self._filtro.reset()
            self._filtro_session = session_id
        if self._filtro.activo:
            admitidas = []
            visibles = []
            for _obs in observations:
                if self._filtro.actualizar(
                    _obs.track_id, _obs.detection, event_ns
                ):
                    admitidas.append(_obs)
                    if self._filtro.visible(_obs.track_id, event_ns):
                        visibles.append(_obs.detection)
            self._filtro.limpiar(self._tracker.active_ids, event_ns=event_ns)
            self._admitidas = tuple(o.detection for o in admitidas)
            self._visibles = tuple(visibles)
            observations = admitidas
        else:
            self._admitidas = tuple(o.detection for o in observations)
            self._visibles = self._admitidas
        for track_id in [
            tid for tid in self._contexts if tid not in self._tracker.active_ids
        ]:
            if settings.tracking.episode_inheritance_enabled:
                self._graveyard[track_id] = (event_ns, self._contexts[track_id])
            del self._contexts[track_id]

        min_hits = settings.tracking.multi_track_min_hits
        observed_ids = frozenset(o.track_id for o in observations)
        track_updates: list[TrackRuleUpdate] = []
        for observation in observations:
            ctx = self._contexts.get(observation.track_id)
            if ctx is None or ctx.session_id != session_id:
                if self._graveyard_session != session_id:
                    self._graveyard.clear()
                    self._graveyard_session = session_id
                inherited = (
                    None
                    if ctx is not None
                    else (
                        self._inherit(
                            observation.detection.bbox, event_ns=event_ns
                        )
                        or self._inherit_stale(
                            observation.detection.bbox,
                            event_ns=event_ns,
                            observed_ids=observed_ids,
                        )
                    )
                )
                ctx = inherited or _SimpleContext(
                    stabilizer=PostureStabilizer(
                        settings=settings.stabilization
                    ),
                    session_id=session_id,
                )
                ctx.session_id = session_id
                self._contexts[observation.track_id] = ctx
            detection = observation.detection
            ctx.last_bbox = detection.bbox
            raw = classify_posture(
                detection,
                confidence_threshold=self._kp_threshold,
                settings=self._settings.posture,
            )
            stabilized = ctx.stabilizer.update(
                raw.posture, event_ns=event_ns, session_id=session_id
            )
            if observation.hits < min_hits:
                fall = FallUpdate(FallStatus.NORMAL, None, "track_joven")
            else:
                fall = self._step(
                    ctx,
                    stabilized.posture,
                    _extract_features(raw),
                    event_ns=event_ns,
                    session_id=session_id,
                    raw_posture=raw.posture,
                )
            track_update = TrackRuleUpdate(
                track_id=observation.track_id,
                detection=detection,
                continuous=observation.continuous,
                hits=observation.hits,
                raw_posture=raw,
                stabilized_posture=stabilized,
                fall=fall,
            )
            track_updates.append(
                self._apply_sitting_veto(
                    track_update, event_ns=event_ns, session_id=session_id
                )
            )

        # Ausencia (sin observacion este frame): rompe las rachas de
        # evidencia/acuerdo; nunca acredita tiempo (principio FloorTimer).
        seen_ids = {tu.track_id for tu in track_updates}
        for track_id, ctx in self._contexts.items():
            if track_id not in seen_ids:
                ctx.prev_was_evidence = False
                ctx.prev_was_agreement = False
                ctx.prev_step_ns = None

        if not track_updates:
            reason = self._tracker.last_reason or "sin_deteccion"
            return ShadowRuleUpdate(
                TrackingResult(None, False, reason),
                None,
                StabilizedPosture(Posture.UNKNOWN, Posture.UNKNOWN, reason),
                FallUpdate(FallStatus.NORMAL, None, reason),
                (),
                (),
            )
        primary = max(
            track_updates,
            key=lambda item: (_FALL_RANK[item.fall.status], _bbox_area(item.detection)),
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
            (),
        )
