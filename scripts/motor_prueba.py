"""Shared fall-rule engine factory for the existing validation viewers."""

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fallmonitor.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from fallmonitor.reglas.motor_simple import SimpleRuleEngine  # noqa: E402
from fallmonitor.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "visor_prueba.json"

# Allowlist opt-in de perfiles (S51): C2 es el visor actual y el único
# default; el resto son candidatas experimentales que solo se usan si el
# operador las elige explícitamente. Ninguna queda promocionada por este
# selector. Un nombre fuera de la lista falla: nunca hay fallback a C2.
PERFILES = {
    "c2": CONFIG_PATH,
    "c8": ROOT / "configs" / "candidata_s27_c8_experimental.json",
    "c8gap": ROOT / "configs" / "candidata_s28_c8gap_experimental.json",
    "trunk20": ROOT / "configs" / "candidata_s29_c8gap_trunk20_experimental.json",
    "shift20": ROOT / "configs" / "candidata_s29_shift20_experimental.json",
    # Candidatas H6 @15 FPS (conf 0,10 en replay; opt-in, sin promover):
    "h6_conservador": ROOT / "configs" / "candidata_h6_ratio06_lying125_experimental.json",
    "h6_equilibrado": ROOT / "configs" / "candidata_h6_ratio03_experimental.json",
    "h6_sensible": ROOT / "configs" / "candidata_h6_shift20grouping_experimental.json",
    "h6_equilibrado_estatico": ROOT / "configs" / "candidata_h6_equilibrado_estatico_experimental.json",
    "h6_equilibrado_estatico_sentado": ROOT / "configs" / "candidata_h6_equilibrado_estatico_sentado_experimental.json",
    "h6_equilibrado_estatico_sentado_d005": ROOT / "configs" / "candidata_h6_equilibrado_estatico_sentado_d005_experimental.json",
    "h6_equilibrado_estatico_sentado_d005_agrupado": ROOT / "configs" / "candidata_h6_equilibrado_estatico_sentado_d005_agrupado_experimental.json",
    "h6_flexion_prueba": ROOT / "configs" / "candidata_h6_flexion_prueba_experimental.json",
    "h6_equilibrado_estatico_sentado_d005_agrupado_dedup": ROOT / "configs" / "candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json",
    "h6_gate_prueba": ROOT / "configs" / "candidata_h6_gate_prueba_experimental.json",
    "motor_simplificado_s1": ROOT / "configs" / "motor_simplificado_s1_experimental.json",
    "motor_simplificado_s2": ROOT / "configs" / "motor_simplificado_s2_experimental.json",
    "motor_simple_v1": ROOT / "configs" / "motor_simple_v1_experimental.json",
    "motor_estricto": ROOT / "configs" / "motor_estricto_original_experimental.json",
}
PERFIL_POR_DEFECTO = "c2"


def ruta_perfil(perfil: str) -> Path:
    """Ruta del perfil permitido; un nombre desconocido lanza ``ValueError``."""
    try:
        return PERFILES[perfil]
    except KeyError as error:
        raise ValueError(
            f"perfil desconocido: {perfil!r}; válidos: {sorted(PERFILES)}"
        ) from error


class _RecordingEngine:
    """Pass-through wrapper logging per-track transitions/events (JSONL).

    Never alters decisions: records status changes and fall events with
    raw/stabilized posture and mean hip angle. Enabled only when the
    FALLMONITOR_TRACE env var names an output file.
    """

    def __init__(self, inner, path: Path) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_prev_status", {})
        object.__setattr__(self, "_prev_session", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    @staticmethod
    def _mean_angle(tr, attr):
        if tr.raw_posture is None:
            return None
        angles = [
            getattr(side, attr)
            for side in (tr.raw_posture.features.left, tr.raw_posture.features.right)
            if getattr(side, attr) is not None
        ]
        return round(sum(angles) / len(angles), 1) if angles else None

    def update(self, detections, *, event_ns, session_id):
        result = self._inner.update(
            detections, event_ns=event_ns, session_id=session_id
        )
        records = []
        if self._prev_session != session_id:
            records.append(
                {"kind": "session_start", "ts_ns": event_ns, "session": session_id}
            )
            self._prev_session = session_id
            self._prev_status = {}
        for tr in result.tracks:
            status = tr.fall.status.value
            changed = self._prev_status.get(tr.track_id) != status
            if changed:
                self._prev_status[tr.track_id] = status
            hip_y = shoulder_y = None
            if tr.raw_posture is not None:
                hips = [
                    s.hip[1]
                    for s in (tr.raw_posture.features.left, tr.raw_posture.features.right)
                    if s.hip is not None
                ]
                shoulders = [
                    s.shoulder[1]
                    for s in (tr.raw_posture.features.left, tr.raw_posture.features.right)
                    if s.shoulder is not None
                ]
                if hips:
                    hip_y = round(sum(hips) / len(hips), 1)
                if shoulders:
                    shoulder_y = round(sum(shoulders) / len(shoulders), 1)
            records.append(
                {
                    "ts_ns": event_ns,
                    "session": session_id,
                    "track": tr.track_id,
                    "raw": tr.raw_posture.posture.value if tr.raw_posture else None,
                    "est": tr.stabilized_posture.posture.value
                    if tr.stabilized_posture
                    else None,
                    "status": status,
                    "reason": tr.fall.reason,
                    "event": tr.fall.event is not None,
                    "changed": changed,
                    "hip_deg": self._mean_angle(tr, "hip_angle_deg"),
                    "thigh_deg": self._mean_angle(tr, "thigh_angle_deg"),
                    "knee_deg": self._mean_angle(tr, "knee_angle_deg"),
                    "trunk_deg": self._mean_angle(tr, "trunk_angle_deg"),
                    "hip_y": hip_y,
                    "shoulder_y": shoulder_y,
                    "bbox": [round(v) for v in tr.detection.bbox],
                    "hits": tr.hits,
                }
            )
        if records:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                for record in records:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return result


def crear_motor_prueba(perfil: str = PERFIL_POR_DEFECTO) -> ShadowRuleEngine | SimpleRuleEngine:
    """Load the selected, shared configuration for both local viewers.

    ``perfil`` elige un JSON de la allowlist (C2 por defecto). Un error de
    lectura o de parseo del JSON se propaga tal cual: no se sustituye por C2.
    ``motor_simple_v1`` usa el núcleo simple (misma observación/tracking).
    """
    settings = load_shadow_rule_settings(ruta_perfil(perfil))
    if perfil == "motor_simple_v1":
        engine = SimpleRuleEngine(settings=settings)
    else:
        engine = ShadowRuleEngine(settings=settings)
    trace_path = os.environ.get("FALLMONITOR_TRACE")
    if trace_path:
        return _RecordingEngine(engine, Path(trace_path))
    return engine
