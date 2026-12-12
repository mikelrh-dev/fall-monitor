"""S45/F1: medicion frame-a-frame de transiciones (solo medicion, sin cablear nada).

Reproduce en memoria, sobre la cache train definitiva (solo lectura), tres
bloques sobre los eventos binarios del replay S41:

A) Tiempos de activacion y deficit de persistencia en los FN
   ``candidato_en_curso`` de S41 (trunk20: 12, C2: 14) + controles TP
   (hasta 10 por perfil) con historial ``candidato_en_curso`` que acaban
   confirmando. El deficit se calcula contra la regla exacta de confirmacion
   del motor (ver ``CONFIRMATION_RULE``) y se etiqueta SIEMPRE como
   contrafactual descriptivo: nunca se afirma que el evento habria confirmado.

B) Near-miss por frame en los FN ``sin_candidato_geometria`` (trunk20: 7,
   C2: 12): maximos geometricos sobre TODOS los frames del track primario y
   margen contra los umbrales del perfil activo, mas un conjunto relajado
   declarado explicitamente (descriptivo).

C) Propuestas de transicion P1-P3 pre-registradas (odd/tasks/
   fall-rule-engine-s45.md L1) con bandas de sensibilidad x0.85/x1.15 sobre
   los umbrales de descenso, evaluadas sobre los 652 eventos binarios con el
   perfil trunk20_c8gap (el perfil usado para los grupos FN de S41).

No se persiste JSONL crudo: las trazas se agregan en memoria. Solo lectura de
la cache train e66d...; nunca se abren val/test/holdout/test_real ni la cache
b2c1. Escritura limitada a experiments/s45/**.

Uso (raiz del repo):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    C:\\Users\\mikel\\anaconda3\\envs\\pia-gpu\\python.exe -B experiments/s45/medicion_transiciones_s45.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.trazar_cache_tracks import (  # noqa: E402
    configuracion_con_overlay,
    motor_con_overlay,
    trazar_evento,
)
from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from entrega_v2.contracts import Detection, Keypoint  # noqa: E402
from entrega_v2.reglas.clasificador_postura import classify_posture  # noqa: E402
from entrega_v2.reglas.evento_caida import FallStatus  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine, _FALL_RANK  # noqa: E402

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTS = 670
N_BINARY = 652
N_MIXED = 18

S41_REPLAY = ROOT / "experiments" / "s41" / "salidas" / "replay_resumenes_s41.json"
S41_CLASIF = ROOT / "experiments" / "s41" / "salidas" / "clasificacion_s41.json"
SALIDA_JSON_DEFAULT = (
    ROOT / "experiments" / "s45" / "salidas" / "medicion_transiciones_s45.json"
)

# Overlays copiados literalmente de experiments/s41/replay_resumenes_s41.py.
_C8GAP: dict[str, Any] = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
        "max_gap_ns": 750_000_000,
    },
}
_TRUNK20: dict[str, Any] = {"posture": {"lying_trunk_min_deg": 20}}


def _fusionar(*overlays: Mapping[str, Any]) -> dict[str, Any]:
    fusion: dict[str, Any] = {}
    for overlay in overlays:
        for seccion, campos in overlay.items():
            fusion.setdefault(seccion, {}).update(campos)
    return fusion


PERFILES: dict[str, tuple[dict[str, Any], str]] = {
    "c2": (
        {},
        "visor config (configs/visor_prueba.json): ancla C2 (trunk lying 25 deg)",
    ),
    "trunk20_c8gap": (
        _fusionar(_C8GAP, _TRUNK20),
        "c8gap + posture.lying_trunk_min_deg=20 (perfil trunk20 de S41)",
    ),
}

# Control de confusion esperado (solo trunk20 se reproduce completo aqui).
ESPERADO_CONFUSION = {
    "trunk20_c8gap": {"tp": 363, "fp": 57, "fn": 30, "tn": 202},
}
# Conteos de subconjuntos FN fijados por S41 (clasificacion_s41.json).
ESPERADO_FN = {
    "c2": {"candidato_en_curso": 14, "sin_candidato_geometria": 12},
    "trunk20_c8gap": {"candidato_en_curso": 12, "sin_candidato_geometria": 7},
}

# Definiciones pre-registradas (odd/tasks/fall-rule-engine-s45.md L1).
P1_DESCENT_TORSO = 0.8
P1_WINDOW_S = 1.0
P1_MIN_SUSTAINED_FRAMES = 2
P2_PRIOR_TRUNK_DEG = 60.0
P2_HORIZONTAL_TRUNK_DEG = 25.0
P2_PRIOR_S = 2.0
P3_DESCENT_TORSO = 0.4
P3_SEQ_S = 2.0
BANDAS = (("x0.85", 0.85), ("x1.00", 1.0), ("x1.15", 1.15))
CLAVES_PROPUESTAS = (
    "P1@x0.85",
    "P1@x1.00",
    "P1@x1.15",
    "P2",
    "P3@x0.85",
    "P3@x1.00",
    "P3@x1.15",
)

LIMITE_CONTROLES_TP = 10

# Procedencia exacta de los helpers reutilizados (path:line).
HELPER_PROVENANCE = (
    {
        "path": "src/entrega_v2/reglas/rasgos_pose.py:55-64",
        "what": "trunk_angle_deg por lado = atan2(|dx|, |dy|) hombro->cadera (orientacion desde vertical)",
    },
    {
        "path": "src/entrega_v2/reglas/rasgos_pose.py:107",
        "what": "torso_length_px = distancia hombro-cadera por lado",
    },
    {
        "path": "src/entrega_v2/reglas/rasgos_pose.py:111-138",
        "what": "extract_pose_features: features por lado + bbox_aspect_ratio + bbox_height_px",
    },
    {
        "path": "src/entrega_v2/reglas/clasificador_postura.py:36-60",
        "what": "_lying_matches: puerta LYING = trunk >= lying_trunk_min_deg y aspect >= lying_bbox_aspect_min",
    },
    {
        "path": "src/entrega_v2/reglas/motor_sombra.py:375-424",
        "what": "_motion_sample: hip_y/shoulder_y/trunk = media de lados visibles; torso = media; altura = bbox height",
    },
    {
        "path": "src/entrega_v2/reglas/evento_caida.py:597-675",
        "what": "_motion_candidate_onset: formulas de descenso, velocidad de hombros, rotacion y compresion; ventana [min_motion_window, max_motion_window]; rama recumbente",
    },
    {
        "path": "src/entrega_v2/reglas/evento_caida.py:520-559",
        "what": "regla de confirmacion (secuencia de LYING o lying_since + lying_confirmation)",
    },
    {
        "path": "src/entrega_v2/reglas/evento_caida.py:392-518,467-480",
        "what": "resets: hueco_temporal, recuperacion_observada, candidato_caducado, pose_no_fiable; timeout de candidato",
    },
    {
        "path": "src/entrega_v2/reglas/evento_caida.py:305-340",
        "what": "observe_missing: conserva candidato durante gap de pose hasta pose_gap_tolerance",
    },
    {
        "path": "src/entrega_v2/reglas/motor_sombra.py:236-242",
        "what": "track primario por frame = max(rank de fall status, area de bbox)",
    },
    {
        "path": "configs/visor_prueba.json:22-36",
        "what": "seccion fall del visor: umbrales, tolerancias, timeout y ventana de movimiento",
    },
)


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[int(position)]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _median(values: Sequence[float]) -> float | None:
    return statistics.median(values) if values else None


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


def _rate(numerator: int, denominator: int) -> dict[str, Any]:
    return {
        "n": numerator,
        "of": denominator,
        "rate": round(numerator / denominator, 6) if denominator else None,
    }


def _cache_paths() -> dict[str, Path]:
    cache_dir = CACHE_ROOT / CACHE_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTS:
        raise SystemExit(
            f"ERROR: se esperaban {N_EVENTS} eventos en {cache_dir} y hay {len(rutas)}"
        )
    return {ruta.stem: ruta for ruta in rutas}


def _count_runs(flags: Sequence[bool]) -> int:
    runs = 0
    previous = False
    for flag in flags:
        if flag and not previous:
            runs += 1
        previous = flag
    return runs


# ---------------------------------------------------------------------------
# Reconstruccion exacta de MotionSample desde una fila track de la traza
# ---------------------------------------------------------------------------


def _sample_from_record(
    record: Mapping[str, Any], settings, event_id: str
) -> tuple[Any | None, str | None, bool]:
    """MotionSample exacto via classify_posture + ShadowRuleEngine._motion_sample.

    Devuelve (sample, postura_raw, reconstruccion_ok). ``reconstruccion_ok``
    compara la postura reclasificada con la que la traza expone para el mismo
    frame (debe coincidir siempre; se cuenta cualquier discrepancia).
    """
    try:
        detection = Detection(
            bbox=tuple(float(value) for value in record["bbox"]),
            confidence=float(record["confidence"]),
            keypoints=tuple(
                Keypoint(x=float(point[0]), y=float(point[1]), confidence=float(point[2]))
                for point in record["keypoints"]
            ),
        )
    except Exception:  # bbox degenerada o keypoint invalido: se declara, no se inventa
        return None, None, False
    posture_result = classify_posture(
        detection,
        confidence_threshold=settings.posture.keypoint_confidence_threshold,
        settings=settings.posture,
    )
    sample = ShadowRuleEngine._motion_sample(
        detection,
        posture_result,
        event_ns=int(record["timestamp_ns"]),
        session_id=event_id,
    )
    postura = posture_result.posture.value
    return sample, postura, postura == record.get("raw_posture")


# ---------------------------------------------------------------------------
# Track primario y segmentos
# ---------------------------------------------------------------------------


def _frame_records(records: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [record for record in records if record["record_kind"] == "frame"]


def _primary_sequence(
    records: Sequence[Mapping[str, Any]],
) -> list[tuple[int, int, Mapping[str, Any]]]:
    """(frame_position, track_id, fila track) del track primario por frame.

    Misma regla que motor_sombra.py:236-242: max(fall rank, area de bbox).
    """
    por_frame: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if record["record_kind"] == "track":
            por_frame[int(record["frame_position"])].append(record)
    secuencia: list[tuple[int, int, Mapping[str, Any]]] = []
    for position in sorted(por_frame):
        filas = por_frame[position]
        primaria = max(
            filas,
            key=lambda fila: (
                _FALL_RANK[FallStatus(fila["fall_status"])],
                (fila["bbox"][2] - fila["bbox"][0])
                * (fila["bbox"][3] - fila["bbox"][1]),
            ),
        )
        secuencia.append((position, int(primaria["track_id"]), primaria))
    return secuencia


def _segments(
    secuencia: Sequence[tuple[int, int, Mapping[str, Any]]],
) -> list[list[tuple[int, int, Mapping[str, Any]]]]:
    """Rachas maximales del mismo track_id en la secuencia primaria."""
    segments: list[list[tuple[int, int, Mapping[str, Any]]]] = []
    actual: list[tuple[int, int, Mapping[str, Any]]] = []
    for item in secuencia:
        if actual and item[1] != actual[-1][1]:
            segments.append(actual)
            actual = []
        actual.append(item)
    if actual:
        segments.append(actual)
    return segments


def _segment_samples(
    segment: Sequence[tuple[int, int, Mapping[str, Any]]],
    settings,
    event_id: str,
    contadores: Counter,
) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for position, _track_id, fila in segment:
        sample, postura, ok = _sample_from_record(fila, settings, event_id)
        contadores["reconstrucciones"] += 1
        if not ok:
            contadores["reconstruccion_discrepante"] += 1
        if sample is None:
            contadores["sin_motion_sample"] += 1
            continue
        samples.append(
            {
                "ts": int(sample.event_ns),
                "pos": position,
                "hip_y": sample.hip_y,
                "shoulder_y": sample.shoulder_y,
                "trunk": sample.trunk_angle_deg,
                "torso": sample.torso_length_px,
                "height": sample.person_height_px,
                "posture": sample.posture.value,
                "raw_posture": postura,
            }
        )
    return samples


# ---------------------------------------------------------------------------
# Parte C: propuestas P1-P3
# ---------------------------------------------------------------------------


def _descent_window_1s(samples: Sequence[Mapping[str, Any]]) -> list[float | None]:
    descensos: list[float | None] = []
    for index, sample in enumerate(samples):
        mejor: float | None = None
        for previous in range(index - 1, -1, -1):
            dt_s = (sample["ts"] - samples[previous]["ts"]) / 1e9
            if dt_s > P1_WINDOW_S:
                break
            if dt_s <= 0:
                continue
            descenso = sample["hip_y"] - samples[previous]["hip_y"]
            if mejor is None or descenso > mejor:
                mejor = descenso
        descensos.append(mejor)
    return descensos


def _p1_episodes(samples: Sequence[Mapping[str, Any]], k: float) -> int:
    descensos = _descent_window_1s(samples)
    condicion = [
        descenso is not None and descenso >= k * sample["torso"]
        for descenso, sample in zip(descensos, samples)
    ]
    sostenido = [False] * len(condicion)
    for index in range(1, len(condicion)):
        sostenido[index] = (
            condicion[index]
            and condicion[index - 1]
            and samples[index]["pos"] == samples[index - 1]["pos"] + 1
        )
    return _count_runs(sostenido)


def _p2_episodes(samples: Sequence[Mapping[str, Any]]) -> int:
    disparo = [False] * len(samples)
    for index, sample in enumerate(samples):
        if sample["trunk"] < P2_HORIZONTAL_TRUNK_DEG:
            for previous in range(index - 1, -1, -1):
                dt_s = (sample["ts"] - samples[previous]["ts"]) / 1e9
                if dt_s > P2_PRIOR_S:
                    break
                if samples[previous]["trunk"] > P2_PRIOR_TRUNK_DEG:
                    disparo[index] = True
                    break
    return _count_runs(disparo)


def _p3_episodes(samples: Sequence[Mapping[str, Any]], k: float) -> int:
    descensos = _descent_window_1s(samples)
    descenso_ok = [
        descenso is not None and descenso >= k * sample["torso"]
        for descenso, sample in zip(descensos, samples)
    ]
    disparo = [False] * len(samples)
    for index, sample in enumerate(samples):
        if sample["trunk"] < P2_HORIZONTAL_TRUNK_DEG:
            for previous in range(index, -1, -1):
                dt_s = (sample["ts"] - samples[previous]["ts"]) / 1e9
                if dt_s > P3_SEQ_S:
                    break
                if descenso_ok[previous]:
                    disparo[index] = True
                    break
    return _count_runs(disparo)


def _proposal_counts(
    samples: Sequence[Mapping[str, Any]], bandas: Sequence[tuple[str, float]]
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for nombre, multiplicador in bandas:
        counts[f"P1@{nombre}"] = _p1_episodes(samples, P1_DESCENT_TORSO * multiplicador)
    counts["P2"] = _p2_episodes(samples)
    for nombre, multiplicador in bandas:
        counts[f"P3@{nombre}"] = _p3_episodes(samples, P3_DESCENT_TORSO * multiplicador)
    return counts


# ---------------------------------------------------------------------------
# Parte A: instancias de candidato, resets y deficit
# ---------------------------------------------------------------------------


def _rows_by_track(
    records: Sequence[Mapping[str, Any]],
) -> dict[int, list[Mapping[str, Any]]]:
    tracks: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        if record["record_kind"] in ("track", "absent_track"):
            tracks[int(record["track_id"])].append(record)
    return tracks


def _candidate_instances(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Instancias de candidato = rachas consecutivas con el mismo candidate_start_ns."""
    instancias: list[dict[str, Any]] = []
    for track_id, rows in sorted(_rows_by_track(records).items()):
        actual: list[Mapping[str, Any]] | None = None
        start_actual: int | None = None
        for row in rows:
            trace = row.get("fall_candidate_trace")
            start = trace.get("candidate_start_ns") if trace else None
            if actual is not None and start is not None and start == start_actual:
                actual.append(row)
                continue
            if actual is not None:
                # Una fila posterior con otro start (o None) demuestra que la
                # instancia termino antes de esta fila.
                instancias.append(
                    _cerrar_instancia(track_id, start_actual, actual, ended_by_next=True)
                )
                actual = None
                start_actual = None
            if start is not None:
                actual = [row]
                start_actual = start
        if actual is not None:
            instancias.append(
                _cerrar_instancia(track_id, start_actual, actual, ended_by_next=False)
            )
    instancias.sort(key=lambda item: (item["start_ns"], item["track_id"]))
    return instancias


ENDING_OUTCOMES = {
    "hueco_temporal",
    "recuperacion_observada",
    "candidato_caducado",
    "pose_no_fiable",
    "track_ausente",
    "track_expirado",
    "confirmado",
    "sesion_nueva",
    "timestamp_no_monotono",
}


def _cerrar_instancia(
    track_id: int,
    start_ns: int | None,
    rows: Sequence[Mapping[str, Any]],
    *,
    ended_by_next: bool,
) -> dict[str, Any]:
    last_trace = rows[-1].get("fall_candidate_trace") or {}
    last_outcome = last_trace.get("candidate_outcome")
    if last_outcome == "confirmado":
        end_reason = "confirmado"
    elif last_outcome in ENDING_OUTCOMES:
        end_reason = str(last_outcome)
    else:
        end_reason = "extincion_entre_filas"
    outcomes = Counter(
        (row.get("fall_candidate_trace") or {}).get("candidate_outcome")
        for row in rows[1:]
        if (row.get("fall_candidate_trace") or {}).get("candidate_outcome")
    )
    lying_rows = [
        row
        for row in rows
        if row["record_kind"] == "track" and row.get("raw_posture") == "LYING"
    ]
    last_track_row = next(
        (row for row in reversed(rows) if row["record_kind"] == "track"), None
    )
    return {
        "track_id": track_id,
        "start_ns": start_ns,
        "end_ns": int(rows[-1]["timestamp_ns"]),
        "n_rows": len(rows),
        "lying_count": len(lying_rows),
        "last_posture": (
            last_track_row.get("raw_posture") if last_track_row is not None else None
        ),
        "end_reason": end_reason,
        "outcomes": dict(sorted(outcomes.items())),
        "last_trace": {
            key: last_trace.get(key)
            for key in (
                "candidate_start_ns",
                "lying_since_ns",
                "candidate_elapsed_ns",
                "event_ns",
                "candidate_outcome",
            )
        },
        "live_at_end": (not ended_by_next) and end_reason not in ENDING_OUTCOMES,
    }


def _deficit(
    instancia: Mapping[str, Any],
    *,
    transition_sequence_enabled: bool,
    transition_min_lying_samples: int,
    lying_confirmation_ns: int,
    candidate_timeout_ns: int,
    dt_median_s: float,
) -> dict[str, Any]:
    """Deficit de persistencia al final del evento (contrafactual descriptivo).

    Bajo geometria congelada (el track sigue observando frames LYING): cuantos
    frames LYING sostenidos faltarian para que la regla exacta de confirmacion
    se cumpliera. Nunca se afirma que habria confirmado.
    """
    trace = instancia["last_trace"]
    lying_count = int(instancia["lying_count"])
    last_posture = instancia["last_posture"]
    elapsed_ns = trace.get("candidate_elapsed_ns")
    lying_since = trace.get("lying_since_ns")
    event_ns = trace.get("event_ns")
    resultado: dict[str, Any] = {
        "track_id": instancia["track_id"],
        "candidate_start_ns": instancia["start_ns"],
        "last_posture": last_posture,
        "lying_count": lying_count,
        "lying_since_ns": lying_since,
        "candidate_elapsed_s": (
            round(elapsed_ns / 1e9, 6) if elapsed_ns is not None else None
        ),
        "frozen_geometry_assumption": (
            "frames LYING sostenidos desde el fin del evento con la ultima "
            "geometria observada"
        ),
        "descriptive_counterfactual": True,
        "would_have_confirmed": False,
    }
    if transition_sequence_enabled:
        frames_needed = max(0, transition_min_lying_samples - lying_count)
        regla = (
            "transition_sequence: lying_count >= "
            f"{transition_min_lying_samples} (span 0) -- evento_caida.py:532-539"
        )
    else:
        if last_posture == "LYING" and lying_since is not None and event_ns is not None:
            remaining_s = max(
                0.0,
                lying_confirmation_ns / 1e9 - (int(event_ns) - int(lying_since)) / 1e9,
            )
            frames_needed = max(1, math.ceil(remaining_s / dt_median_s)) if remaining_s > 0 else 1
        else:
            frames_needed = 1 + math.ceil(lying_confirmation_ns / 1e9 / dt_median_s)
        regla = (
            "lying_since + lying_confirmation_ns "
            f"({lying_confirmation_ns / 1e6} ms) -- evento_caida.py:540-544"
        )
    resultado["rule"] = regla
    resultado["frames_needed_lower"] = frames_needed
    resultado["seconds_needed_lower"] = _round(frames_needed * dt_median_s, 6)
    resultado["last_posture_is_upright"] = last_posture in ("STANDING", "SITTING")
    resultado["recovery_tolerance_note"] = (
        "candidate_recovery_tolerance_ns=750 ms: si el track sigue erguido, el "
        "candidato se limpia antes de que llegue cualquier frame LYING; "
        "recovery_since no se expone en la traza (no medido)."
        if last_posture in ("STANDING", "SITTING")
        else None
    )
    if elapsed_ns is not None:
        remaining_timeout_s = max(0.0, (candidate_timeout_ns - elapsed_ns) / 1e9)
        resultado["timeout_remaining_s"] = _round(remaining_timeout_s, 6)
        resultado["would_expire_before_confirming"] = (
            frames_needed * dt_median_s > remaining_timeout_s
        )
    else:
        resultado["timeout_remaining_s"] = None
        resultado["would_expire_before_confirming"] = None
    return resultado


def _analizar_en_curso(
    records: Sequence[Mapping[str, Any]],
    settings,
    event_id: str,
) -> dict[str, Any]:
    frames = _frame_records(records)
    start_ts = int(frames[0]["timestamp_ns"]) if frames else None
    end_ts = int(frames[-1]["timestamp_ns"]) if frames else None
    dt_values = [
        (int(b["timestamp_ns"]) - int(a["timestamp_ns"])) / 1e9
        for a, b in zip(frames, frames[1:])
        if int(b["timestamp_ns"]) > int(a["timestamp_ns"])
    ]
    dt_median_s = statistics.median(dt_values) if dt_values else 0.0
    instancias = _candidate_instances(records)
    for instancia in instancias:
        instancia["start_rel_s"] = (
            _round((instancia["start_ns"] - start_ts) / 1e9)
            if instancia["start_ns"] is not None and start_ts is not None
            else None
        )
        instancia["end_rel_s"] = (
            _round((instancia["end_ns"] - start_ts) / 1e9) if start_ts is not None else None
        )
    primeras = [i for i in instancias if i["start_ns"] is not None]
    primera_activacion = min((i["start_ns"] for i in primeras), default=None)
    vivas = [i for i in instancias if i["live_at_end"]]
    deficits = [
        _deficit(
            instancia,
            transition_sequence_enabled=settings.fall.transition_sequence_enabled,
            transition_min_lying_samples=settings.fall.transition_min_lying_samples,
            lying_confirmation_ns=settings.fall.lying_confirmation_ns,
            candidate_timeout_ns=settings.fall.candidate_timeout_ns,
            dt_median_s=dt_median_s,
        )
        for instancia in vivas
    ]
    resets = Counter(
        instancia["end_reason"]
        for instancia in instancias
        if not instancia["live_at_end"] and instancia["end_reason"] != "confirmado"
    )
    confirmadas = [i for i in instancias if i["end_reason"] == "confirmado"]
    return {
        "event_id": event_id,
        "dataset": str(frames[0].get("dataset") if frames else "unknown"),
        "label": str(frames[0].get("label") if frames else ""),
        "n_frames": len(frames),
        "event_start_ns": start_ts,
        "event_end_ns": end_ts,
        "dt_median_s": _round(dt_median_s),
        "first_activation_ns": primera_activacion,
        "first_activation_rel_s": (
            _round((primera_activacion - start_ts) / 1e9)
            if primera_activacion is not None and start_ts is not None
            else None
        ),
        "duration_after_activation_s": (
            _round((end_ts - primera_activacion) / 1e9)
            if primera_activacion is not None and end_ts is not None
            else None
        ),
        "frames_after_activation": (
            sum(1 for frame in frames if int(frame["timestamp_ns"]) >= primera_activacion)
            if primera_activacion is not None
            else 0
        ),
        "n_instances": len(instancias),
        "n_instances_confirmed": len(confirmadas),
        "instances": instancias,
        "resets_before_end": dict(sorted(resets.items())),
        "live_at_end": [i["track_id"] for i in vivas],
        "deficits": deficits,
        "deficit_frames_needed_max": (
            max(d["frames_needed_lower"] for d in deficits) if deficits else None
        ),
        "deficit_seconds_lower_max": (
            max(d["seconds_needed_lower"] for d in deficits) if deficits else None
        ),
        "any_would_expire_before_confirming": (
            any(d["would_expire_before_confirming"] for d in deficits)
            if deficits
            else None
        ),
    }


def _duraciones_control(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    instancias = _candidate_instances(records)
    confirmadas = [i for i in instancias if i["end_reason"] == "confirmado"]
    duraciones = [
        (i["end_ns"] - i["start_ns"]) / 1e9
        for i in confirmadas
        if i["start_ns"] is not None
    ]
    return {
        "n_instances": len(instancias),
        "n_confirmed": len(confirmadas),
        "durations_s": [_round(d) for d in duraciones],
        "median_s": _round(_median(duraciones)),
    }


# ---------------------------------------------------------------------------
# Parte B: near-miss por frame
# ---------------------------------------------------------------------------


def _near_miss_event(
    records: Sequence[Mapping[str, Any]],
    settings,
    event_id: str,
    contadores: Counter,
) -> dict[str, Any]:
    frames = _frame_records(records)
    secuencia = _primary_sequence(records)
    segmentos = _segments(secuencia)

    trunk_values: list[float] = []
    side_trunk_max: float | None = None
    aspect_max: float | None = None
    lying_gate_margin_max: float | None = None
    descent_max: float | None = None
    shoulder_max: float | None = None
    compression_max: float | None = None
    rotation_max: float | None = None
    recumbent_max: float | None = None
    recumbent_stale_max: float | None = None
    descent_max_stale: float | None = None
    shoulder_max_stale: float | None = None
    n_comparaciones = 0
    n_comparaciones_stale = 0
    n_frames_sin_historial_upright = 0
    n_frames_postura_actual_no_valida = 0
    n_frames_lying = 0
    relaxed_hit: dict[str, Any] | None = None

    min_window_s = settings.fall.min_motion_window_ns / 1e9
    max_window_s = settings.fall.max_motion_window_ns / 1e9
    max_gap_ns = settings.fall.max_gap_ns
    posturas_actuales_validas = ("LYING", "SITTING", "STANDING")

    for segmento in segmentos:
        samples = _segment_samples(segmento, settings, event_id, contadores)
        # Indice del ultimo reset por hueco (> fall.max_gap_ns): _samples se
        # vacia en ese frame (evento_caida.py:392-406) y nada anterior cuenta.
        reset_index = 0
        for index in range(1, len(samples)):
            if samples[index]["ts"] - samples[index - 1]["ts"] > max_gap_ns:
                reset_index = index
        for index, sample in enumerate(samples):
            trunk_values.append(sample["trunk"])
            if sample["raw_posture"] == "LYING":
                n_frames_lying += 1
            fila = segmento[index][2]
            geometry = fila["geometry"]
            aspect = geometry.get("bbox_aspect_ratio")
            if aspect is not None and (aspect_max is None or aspect > aspect_max):
                aspect_max = aspect
            trunk_frame: float | None = None
            for side in ("left", "right"):
                trunk_side = geometry[side].get("trunk_angle_deg")
                if trunk_side is None:
                    continue
                if side_trunk_max is None or trunk_side > side_trunk_max:
                    side_trunk_max = trunk_side
                if trunk_frame is None or trunk_side > trunk_frame:
                    trunk_frame = trunk_side
            if trunk_frame is not None and aspect is not None:
                margen_frame = min(
                    trunk_frame - settings.posture.lying_trunk_min_deg,
                    aspect - settings.posture.lying_bbox_aspect_min,
                )
                if lying_gate_margin_max is None or margen_frame > lying_gate_margin_max:
                    lying_gate_margin_max = margen_frame

            descent_frame: float | None = None
            shoulder_frame: float | None = None
            upright_comparison = False
            if sample["posture"] not in posturas_actuales_validas:
                # Mismo pre-requisito que _motion_candidate_onset (evento_caida.py:598-599).
                n_frames_postura_actual_no_valida += 1
            else:
                for previous in range(index - 1, -1, -1):
                    dt_s = (sample["ts"] - samples[previous]["ts"]) / 1e9
                    if dt_s > max_window_s:
                        break
                    if dt_s < min_window_s:
                        continue
                    prev = samples[previous]
                    if prev["posture"] in ("STANDING", "SITTING"):
                        upright_comparison = True
                        descent = (sample["hip_y"] - prev["hip_y"]) / prev["height"]
                        shoulder = (
                            (sample["shoulder_y"] - prev["shoulder_y"])
                            / prev["height"]
                            / dt_s
                        )
                        rotation = sample["trunk"] - prev["trunk"]
                        compression = 1.0 - sample["height"] / prev["height"]
                        if previous >= reset_index:
                            n_comparaciones += 1
                            descent_frame = (
                                descent if descent_frame is None else max(descent_frame, descent)
                            )
                            shoulder_frame = (
                                shoulder if shoulder_frame is None else max(shoulder_frame, shoulder)
                            )
                            if descent_max is None or descent > descent_max:
                                descent_max = descent
                            if shoulder_max is None or shoulder > shoulder_max:
                                shoulder_max = shoulder
                            if compression_max is None or compression > compression_max:
                                compression_max = compression
                            if rotation_max is None or rotation > rotation_max:
                                rotation_max = rotation
                        else:
                            # Historial que el motor ya habria descartado por hueco.
                            n_comparaciones_stale += 1
                            if descent_max_stale is None or descent > descent_max_stale:
                                descent_max_stale = descent
                            if shoulder_max_stale is None or shoulder > shoulder_max_stale:
                                shoulder_max_stale = shoulder
                    elif prev["posture"] == "LYING" and sample["posture"] == "LYING":
                        # Rama recumbente de _motion_candidate_onset (evento_caida.py:651-674).
                        scale = max(prev["torso"], sample["torso"])
                        recumbent = (sample["hip_y"] - prev["hip_y"]) / scale
                        if previous >= reset_index:
                            if recumbent_max is None or recumbent > recumbent_max:
                                recumbent_max = recumbent
                        elif recumbent_stale_max is None or recumbent > recumbent_stale_max:
                            recumbent_stale_max = recumbent
                if not upright_comparison:
                    n_frames_sin_historial_upright += 1

            margen_lying = None
            if trunk_frame is not None and aspect is not None:
                margen_lying = min(
                    trunk_frame - settings.posture.lying_trunk_min_deg,
                    aspect - settings.posture.lying_bbox_aspect_min,
                )
            descent_rel = (
                descent_frame is not None
                and descent_frame >= 0.85 * settings.fall.min_descent_ratio
            )
            shoulder_rel = (
                shoulder_frame is not None
                and shoulder_frame >= 0.85 * settings.fall.min_shoulder_speed_ratio_per_s
            )
            lying_rel = (
                margen_lying is not None
                and margen_lying >= -0.15 * settings.posture.lying_trunk_min_deg
            )
            if lying_rel and (descent_rel or shoulder_rel) and relaxed_hit is None:
                relaxed_hit = {
                    "ts": sample["ts"],
                    "pos": sample["pos"],
                    "lying_margin": _round(margen_lying),
                    "descent_frame": _round(descent_frame),
                    "shoulder_speed_frame": _round(shoulder_frame),
                }

    return {
        "event_id": event_id,
        "dataset": str(frames[0].get("dataset") if frames else "unknown"),
        "label": str(frames[0].get("label") if frames else ""),
        "n_frames": len(frames),
        "n_primary_frames": len(secuencia),
        "n_segments": len(segmentos),
        "trunk_deg_min": _round(min(trunk_values)) if trunk_values else None,
        "trunk_deg_max": _round(max(trunk_values)) if trunk_values else None,
        "side_trunk_max_deg": _round(side_trunk_max),
        "bbox_aspect_max": _round(aspect_max),
        "descent_ratio_max": _round(descent_max),
        "shoulder_speed_ratio_max": _round(shoulder_max),
        "compression_ratio_max": _round(compression_max),
        "trunk_rotation_deg_max": _round(rotation_max),
        "recumbent_descent_ratio_max": _round(recumbent_max),
        "recumbent_descent_ratio_max_stale_history": _round(recumbent_stale_max),
        "descent_ratio_max_stale_history": _round(descent_max_stale),
        "shoulder_speed_ratio_max_stale_history": _round(shoulder_max_stale),
        "n_upright_comparisons": n_comparaciones,
        "n_upright_comparisons_stale_history": n_comparaciones_stale,
        "n_frames_without_upright_history": n_frames_sin_historial_upright,
        "n_frames_current_posture_not_evaluable": n_frames_postura_actual_no_valida,
        "n_frames_lying": n_frames_lying,
        "max_lying_gate_margin": _round(lying_gate_margin_max),
        "max_gap_ns_used": max_gap_ns,
        "thresholds": {
            "lying_trunk_min_deg": settings.posture.lying_trunk_min_deg,
            "lying_bbox_aspect_min": settings.posture.lying_bbox_aspect_min,
            "min_descent_ratio": settings.fall.min_descent_ratio,
            "min_shoulder_speed_ratio_per_s": settings.fall.min_shoulder_speed_ratio_per_s,
            "min_compression_ratio": settings.fall.min_compression_ratio,
            "min_trunk_rotation_deg": settings.fall.min_trunk_rotation_deg,
            "recumbent_min_descent_ratio": settings.fall.recumbent_min_descent_ratio,
        },
        "margins": {
            "lying_trunk": _round(
                None
                if side_trunk_max is None
                else side_trunk_max - settings.posture.lying_trunk_min_deg
            ),
            "lying_bbox_aspect": _round(
                None
                if aspect_max is None
                else aspect_max - settings.posture.lying_bbox_aspect_min
            ),
            "lying_gate_simultaneous": _round(lying_gate_margin_max),
            "descent": _round(
                None
                if descent_max is None
                else descent_max - settings.fall.min_descent_ratio
            ),
            "shoulder_speed": _round(
                None
                if shoulder_max is None
                else shoulder_max - settings.fall.min_shoulder_speed_ratio_per_s
            ),
            "compression": _round(
                None
                if compression_max is None
                else compression_max - settings.fall.min_compression_ratio
            ),
            "trunk_rotation": _round(
                None
                if rotation_max is None
                else rotation_max - settings.fall.min_trunk_rotation_deg
            ),
            "recumbent_descent": _round(
                None
                if recumbent_max is None
                else recumbent_max - settings.fall.recumbent_min_descent_ratio
            ),
        },
        "relaxed_set": {
            "definition": (
                "mismo frame con postura actual en (LYING,SITTING,STANDING): margen lying "
                "simultaneo por frame (min(max lado trunk - umbral, aspect - umbral)) "
                ">= -0.15*umbral_trunk Y (descenso >= 0.85*min_descent O "
                "velocidad_hombros >= 0.85*min_shoulder_speed) usando solo comparaciones "
                "upright frescas (sin hueco > fall.max_gap_ns) dentro de la ventana de movimiento"
            ),
            "hit": relaxed_hit is not None,
            "frame": relaxed_hit,
            "descriptive_only": True,
        },
    }


# ---------------------------------------------------------------------------
# Replay por evento
# ---------------------------------------------------------------------------


def _analizar_evento(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    *,
    settings,
    motor_factory,
    want_proposals: bool,
    want_en_curso: bool,
    want_near_miss: bool,
    want_control: bool,
    contadores: Counter,
) -> dict[str, Any]:
    event_id = str(header["event_id"])
    records = list(trazar_evento(header, frames, motor_factory))
    frame_rows = _frame_records(records)
    resultado: dict[str, Any] = {
        "event_id": event_id,
        "label": str(header.get("label") or ""),
        "dataset": str(header.get("dataset") or "unknown"),
        "predicted": any(row["fall_primario_evento"] for row in frame_rows),
        "n_frames": len(frame_rows),
    }
    if want_en_curso:
        resultado["en_curso"] = _analizar_en_curso(records, settings, event_id)
    if want_control:
        resultado["control"] = _duraciones_control(records)
    if want_near_miss:
        resultado["near_miss"] = _near_miss_event(records, settings, event_id, contadores)
    if want_proposals:
        secuencia = _primary_sequence(records)
        segmentos = _segments(secuencia)
        conteo = {clave: 0 for clave in CLAVES_PROPUESTAS}
        for segmento in segmentos:
            samples = _segment_samples(segmento, settings, event_id, contadores)
            if not samples:
                continue
            parcial = _proposal_counts(samples, BANDAS)
            for clave, valor in parcial.items():
                conteo[clave] += valor
        motor_activado = any(
            (record.get("fall_candidate_trace") or {}).get("candidate_start_ns")
            is not None
            for record in records
            if record["record_kind"] in ("track", "absent_track")
        )
        resultado["proposals"] = {
            "counts": conteo,
            "motor_activated": motor_activado,
            "n_segments": len(segmentos),
        }
    return resultado


def _replay_pass(
    *,
    nombre_perfil: str,
    event_ids: Sequence[str],
    path_by_id: Mapping[str, Path],
    grupos: Mapping[str, Sequence[str]],
    controles: Sequence[str],
    do_proposals: bool,
) -> dict[str, Any]:
    overlay, _descripcion = PERFILES[nombre_perfil]
    settings = configuracion_con_overlay(overlay)
    motor_factory = lambda: motor_con_overlay(overlay)  # noqa: E731
    grupos_set = {clave: set(ids) for clave, ids in grupos.items()}
    controles_set = set(controles)
    contadores: Counter = Counter()

    eventos: dict[str, Any] = {}
    propuestas_por_evento: dict[str, Any] = {}
    inicio = time.perf_counter()
    for event_id in event_ids:
        ruta = path_by_id[event_id]
        header, frames = _read_event_cache(ruta, cache_id=CACHE_ID, split=SPLIT)
        if str(header["event_id"]) != event_id:
            raise SystemExit(f"ERROR: cabecera {header['event_id']} != fichero {event_id}")
        resultado = _analizar_evento(
            header,
            frames,
            settings=settings,
            motor_factory=motor_factory,
            want_proposals=do_proposals,
            want_en_curso=event_id in grupos_set.get("candidato_en_curso", set()),
            want_near_miss=event_id in grupos_set.get("sin_candidato_geometria", set()),
            want_control=event_id in controles_set,
            contadores=contadores,
        )
        if "proposals" in resultado:
            propuestas_por_evento[event_id] = {
                "label": resultado["label"],
                "predicted": resultado["predicted"],
                **resultado["proposals"],
            }
            del resultado["proposals"]
        eventos[event_id] = resultado
    duracion = time.perf_counter() - inicio
    return {
        "profile": nombre_perfil,
        "seconds": round(duracion, 3),
        "n_events": len(event_ids),
        "events": eventos,
        "proposals": propuestas_por_evento,
        "counters": dict(contadores),
    }


# ---------------------------------------------------------------------------
# Agregados
# ---------------------------------------------------------------------------


def _confusion(propuestas_o_eventos: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    counts = Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0})
    for evento in propuestas_o_eventos.values():
        label = str(evento["label"])
        predicted = bool(evento["predicted"])
        if label == "mixed":
            counts["mixed"] += 1
        elif label == "fall":
            counts["tp" if predicted else "fn"] += 1
        else:
            counts["fp" if predicted else "tn"] += 1
    return dict(counts)


def _resumen_en_curso(eventos: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    deficits = []
    reset_totales: Counter = Counter()
    n_sin_deficit = 0
    for evento in eventos.values():
        en_curso = evento["en_curso"]
        if en_curso["deficit_frames_needed_max"] is not None:
            deficits.append(en_curso["deficit_frames_needed_max"])
        else:
            n_sin_deficit += 1
        reset_totales.update(en_curso["resets_before_end"])
    return {
        "n_events": len(eventos),
        "deficit_frames_median": _median(deficits),
        "deficit_frames_min": min(deficits) if deficits else None,
        "deficit_frames_max": max(deficits) if deficits else None,
        "n_with_deficit_gt0": sum(1 for value in deficits if value > 0),
        "n_no_live_candidate_at_end": n_sin_deficit,
        "resets_total": dict(sorted(reset_totales.items())),
        "per_event": {
            event_id: {
                "first_activation_rel_s": evento["en_curso"]["first_activation_rel_s"],
                "duration_after_activation_s": evento["en_curso"][
                    "duration_after_activation_s"
                ],
                "frames_after_activation": evento["en_curso"]["frames_after_activation"],
                "n_instances": evento["en_curso"]["n_instances"],
                "resets_before_end": evento["en_curso"]["resets_before_end"],
                "live_at_end": evento["en_curso"]["live_at_end"],
                "deficit_frames_needed_max": evento["en_curso"][
                    "deficit_frames_needed_max"
                ],
                "deficit_seconds_lower_max": evento["en_curso"][
                    "deficit_seconds_lower_max"
                ],
                "any_would_expire_before_confirming": evento["en_curso"][
                    "any_would_expire_before_confirming"
                ],
                "dt_median_s": evento["en_curso"]["dt_median_s"],
            }
            for event_id, evento in eventos.items()
        },
    }


def _resumen_near_miss(eventos: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    resumen: dict[str, Any] = {"n_events": len(eventos), "per_event": {}}
    margenes = defaultdict(list)
    for event_id, evento in eventos.items():
        near = evento["near_miss"]
        resumen["per_event"][event_id] = {
            "margins": near["margins"],
            "descent_ratio_max": near["descent_ratio_max"],
            "shoulder_speed_ratio_max": near["shoulder_speed_ratio_max"],
            "descent_ratio_max_stale_history": near["descent_ratio_max_stale_history"],
            "shoulder_speed_ratio_max_stale_history": near[
                "shoulder_speed_ratio_max_stale_history"
            ],
            "side_trunk_max_deg": near["side_trunk_max_deg"],
            "bbox_aspect_max": near["bbox_aspect_max"],
            "n_frames_without_upright_history": near[
                "n_frames_without_upright_history"
            ],
            "n_frames_current_posture_not_evaluable": near[
                "n_frames_current_posture_not_evaluable"
            ],
            "n_upright_comparisons": near["n_upright_comparisons"],
            "n_upright_comparisons_stale_history": near[
                "n_upright_comparisons_stale_history"
            ],
            "n_frames_lying": near["n_frames_lying"],
            "relaxed_set_hit": near["relaxed_set"]["hit"],
        }
        for nombre, valor in near["margins"].items():
            if valor is not None:
                margenes[nombre].append(valor)
    resumen["margins_max"] = {
        nombre: _round(max(valores)) for nombre, valores in sorted(margenes.items())
    }
    stale_descents = [
        evento["near_miss"]["descent_ratio_max_stale_history"]
        for evento in eventos.values()
        if evento["near_miss"]["descent_ratio_max_stale_history"] is not None
    ]
    stale_shoulders = [
        evento["near_miss"]["shoulder_speed_ratio_max_stale_history"]
        for evento in eventos.values()
        if evento["near_miss"]["shoulder_speed_ratio_max_stale_history"] is not None
    ]
    stale_recumbent = [
        evento["near_miss"]["recumbent_descent_ratio_max_stale_history"]
        for evento in eventos.values()
        if evento["near_miss"]["recumbent_descent_ratio_max_stale_history"] is not None
    ]
    resumen["stale_history_max"] = {
        "descent": _round(max(stale_descents)) if stale_descents else None,
        "shoulder_speed": _round(max(stale_shoulders)) if stale_shoulders else None,
        "recumbent_descent": _round(max(stale_recumbent)) if stale_recumbent else None,
        "note": (
            "mejor par geometriko rechazado solo porque entre los dos samples hay un "
            "hueco > fall.max_gap_ns que el motor ya habria reseteado"
        ),
    }
    resumen["n_relaxed_set_hit"] = sum(
        1
        for evento in eventos.values()
        if evento["near_miss"]["relaxed_set"]["hit"]
    )
    return resumen


def _agregar_propuestas(
    propuestas: Mapping[str, Mapping[str, Any]],
    fn_por_causa: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    fall = [
        evento for evento in propuestas.values() if evento["label"] == "fall"
    ]
    adl = [
        evento
        for evento in propuestas.values()
        if evento["label"] not in ("fall", "mixed")
    ]
    tabla: dict[str, Any] = {}
    for clave in CLAVES_PROPUESTAS:
        fall_con = sum(1 for evento in fall if evento["counts"][clave] > 0)
        adl_con = sum(1 for evento in adl if evento["counts"][clave] > 0)
        adl_conteos = [evento["counts"][clave] for evento in adl]
        con_motor = {"fall": 0, "adl": 0}
        sin_motor = {"fall": 0, "adl": 0}
        for evento in propuestas.values():
            if evento["counts"][clave] <= 0:
                continue
            etiqueta = "fall" if evento["label"] == "fall" else "adl"
            if evento["label"] == "mixed":
                continue
            if evento["motor_activated"]:
                con_motor[etiqueta] += 1
            else:
                sin_motor[etiqueta] += 1
        fn_causa = {}
        for causa, ids in fn_por_causa.items():
            n_con = sum(
                1
                for event_id in ids
                if event_id in propuestas
                and propuestas[event_id]["counts"][clave] > 0
            )
            fn_causa[causa] = {"n_with_proposal": n_con, "of": len(ids)}
        tabla[clave] = {
            "coverage_fall": _rate(fall_con, len(fall)),
            "adl_event_rate": _rate(adl_con, len(adl)),
            "adl_proposals_median": _median(adl_conteos),
            "adl_proposals_p90": _percentile(adl_conteos, 0.9),
            "with_motor_activation": con_motor,
            "without_motor_activation": sin_motor,
            "fn_trunk20_by_cause": fn_causa,
        }
    return {
        "n_fall": len(fall),
        "n_adl": len(adl),
        "table": tabla,
    }


def _fn_por_causa(clasificacion: Mapping[str, Any], perfil: str) -> dict[str, list[str]]:
    ids = clasificacion["fn_causes"]["per_profile"][perfil]["ids"]
    return {causa: list(valores) for causa, valores in ids.items() if valores}


def _entorno() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
    }


def _regla_confirmacion() -> dict[str, Any]:
    return {
        "source": "configs/visor_prueba.json:22-36 + src/entrega_v2/reglas/evento_caida.py",
        "c2": {
            "path": "evento_caida.py:520-544 (transition_sequence_enabled=false por defecto)",
            "condition": (
                "en un frame LYING: event_ns - lying_since_ns >= "
                "lying_confirmation_ns (62.5 ms en visor_prueba.json)"
            ),
        },
        "trunk20_c8gap": {
            "path": "evento_caida.py:532-539 (transition_sequence_enabled=true)",
            "condition": (
                "en un frame LYING: lying_count >= transition_min_lying_samples (2) "
                "y last-first >= transition_min_lying_span_ns (0)"
            ),
        },
        "resets": {
            "path": "evento_caida.py:392-406,411-450,481-518,467-480",
            "conditions": [
                "hueco_temporal: gap entre samples > max_gap_ns (750 ms) -> candidato limpiado",
                "recuperacion_observada: postura STANDING/SITTING > candidate_recovery_tolerance_ns (750 ms) -> limpiado",
                "candidato_caducado: duracion > candidate_timeout_ns (4000 ms) -> limpiado",
                "pose_no_fiable: UNKNOWN > candidate_unknown_tolerance_ns (2500 ms) -> limpiado; dentro de tolerancia se conserva",
                "track_ausente/track_expirado: via observe_missing (pose_gap_tolerance_ns=2500 ms) o expiracion de track",
            ],
        },
        "thresholds_from_visor": {
            "lying_confirmation_ns": 62_500_000,
            "candidate_timeout_ns": 4_000_000_000,
            "candidate_recovery_tolerance_ns": 750_000_000,
            "candidate_unknown_tolerance_ns": 2_500_000_000,
            "pose_gap_tolerance_ns": 2_500_000_000,
            "max_gap_ns": 750_000_000,
            "min_motion_window_ns": 100_000_000,
            "max_motion_window_ns": 1_200_000_000,
        },
        "deficit_note": (
            "El deficit es un contrafactual descriptivo bajo geometria congelada "
            "(frames LYING sostenidos); no se afirma que el evento habria confirmado. "
            "lying_count se infiere de las filas track con raw_posture=LYING dentro de "
            "la instancia (cada sample LYING incrementa el contador una vez y solo "
            "_clear_candidate lo resetea, evento_caida.py:526-529,759-778)."
        ),
    }


def _limitations() -> list[str]:
    return [
        "No hay etiquetas de onset: las propuestas miden cobertura/coste, no precision temporal.",
        "El near-miss es un techo descriptivo (margenes por frame), no una mejora medida.",
        "El deficit de persistencia es un contrafactual bajo geometria congelada; no demuestra que el evento habria confirmado.",
        "Las propuestas comparten geometria base con el motor (mismas formulas de src) pero no usan su confirmacion.",
        "El track primario por frame puede cambiar de id; las ventanas temporales nunca cruzan de track (segmentos).",
        "Los eventos mixed (18) se excluyen de las tablas de propuestas por etiqueta.",
        "La parte C se evalua con el perfil trunk20_c8gap (el perfil de los grupos FN de S41); no se re-evalua en C2.",
    ]


def _autocheck(
    fn_ids: Mapping[str, Mapping[str, Sequence[str]]],
    confusion_trunk20: Mapping[str, int],
    determinismo: Mapping[str, Any],
) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for perfil, esperado in ESPERADO_FN.items():
        for causa, valor in esperado.items():
            obtenido = len(fn_ids[perfil][causa])
            checks[f"fn_{perfil}_{causa}"] = {
                "expected": valor,
                "obtained": obtenido,
                "ok": obtenido == valor,
            }
    esperado = ESPERADO_CONFUSION["trunk20_c8gap"]
    checks["confusion_trunk20"] = {
        "expected": {**esperado, "mixed": N_MIXED},
        "obtained": dict(confusion_trunk20),
        "ok": all(confusion_trunk20.get(k) == v for k, v in esperado.items())
        and confusion_trunk20.get("mixed") == N_MIXED,
    }
    checks["determinism_3_events"] = determinismo
    checks["all_ok"] = all(
        check.get("ok", True) for check in checks.values() if isinstance(check, dict)
    )
    return checks


def _determinismo(
    path_by_id: Mapping[str, Path],
    settings,
    motor_factory,
    event_ids: Sequence[str],
) -> dict[str, Any]:
    comparaciones = []
    for event_id in event_ids:
        conteos = []
        for _ in range(2):
            header, frames = _read_event_cache(
                path_by_id[event_id], cache_id=CACHE_ID, split=SPLIT
            )
            records = list(trazar_evento(header, frames, motor_factory))
            secuencia = _primary_sequence(records)
            conteo = Counter()
            contadores: Counter = Counter()
            for segmento in _segments(secuencia):
                samples = _segment_samples(segmento, settings, event_id, contadores)
                if not samples:
                    continue
                for clave, valor in _proposal_counts(samples, BANDAS).items():
                    conteo[clave] += valor
            conteos.append(dict(conteo))
        comparaciones.append(
            {
                "event_id": event_id,
                "run1": conteos[0],
                "run2": conteos[1],
                "equal": conteos[0] == conteos[1],
            }
        )
    return {
        "events": comparaciones,
        "ok": all(item["equal"] for item in comparaciones),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S45/F1: medicion frame-a-frame de transiciones (en_curso, near-miss, "
            "propuestas P1-P3) sobre la cache train definitiva."
        )
    )
    parser.add_argument("--salida", type=Path, default=SALIDA_JSON_DEFAULT)
    args = parser.parse_args(argv)

    inicio_total = time.perf_counter()
    path_by_id = _cache_paths()
    s41_replay = json.loads(S41_REPLAY.read_text(encoding="utf-8"))
    s41_clasif = json.loads(S41_CLASIF.read_text(encoding="utf-8"))
    fn_ids = {
        perfil: _fn_por_causa(s41_clasif, perfil) for perfil in PERFILES
    }
    resumenes = s41_replay["resumenes"]

    def _controles(perfil: str) -> list[str]:
        candidatos = sorted(
            str(record["event_id"])
            for record in resumenes[perfil]
            if record["label_binaria"] == "caida"
            and record["predicted"] == 1
            and record["candidate_outcome"].get("candidato_en_curso", 0) > 0
        )
        return candidatos[:LIMITE_CONTROLES_TP]

    controles = {perfil: _controles(perfil) for perfil in PERFILES}
    grupos = {
        perfil: {
            "candidato_en_curso": fn_ids[perfil].get("candidato_en_curso", []),
            "sin_candidato_geometria": fn_ids[perfil].get(
                "sin_candidato_geometria", []
            ),
        }
        for perfil in PERFILES
    }
    ids_ab = {
        perfil: sorted(
            set(grupos[perfil]["candidato_en_curso"])
            | set(grupos[perfil]["sin_candidato_geometria"])
        )
        for perfil in PERFILES
    }

    # Pasada 1: todos los eventos con trunk20 (control de confusion + propuestas + A/B/controles).
    pasada_trunk20 = _replay_pass(
        nombre_perfil="trunk20_c8gap",
        event_ids=sorted(path_by_id),
        path_by_id=path_by_id,
        grupos=grupos["trunk20_c8gap"],
        controles=controles["trunk20_c8gap"],
        do_proposals=True,
    )
    confusion_trunk20 = _confusion(pasada_trunk20["proposals"])

    # Pasada 2: subconjunto C2 (A/B + controles) con el perfil C2.
    ids_c2 = sorted(set(ids_ab["c2"]) | set(controles["c2"]))
    pasada_c2 = _replay_pass(
        nombre_perfil="c2",
        event_ids=ids_c2,
        path_by_id=path_by_id,
        grupos=grupos["c2"],
        controles=controles["c2"],
        do_proposals=False,
    )

    # Determinismo de propuestas en 3 eventos de muestra (con propuestas).
    muestra = [
        event_id
        for event_id, dato in sorted(pasada_trunk20["proposals"].items())
        if any(valor > 0 for valor in dato["counts"].values())
    ][:3]
    overlay_trunk20, _ = PERFILES["trunk20_c8gap"]
    determinismo = _determinismo(
        path_by_id,
        configuracion_con_overlay(overlay_trunk20),
        lambda: motor_con_overlay(overlay_trunk20),
        muestra,
    )

    eventos_trunk20 = pasada_trunk20["events"]
    eventos_c2 = pasada_c2["events"]
    partes: dict[str, Any] = {
        "per_profile": {
            "c2": {
                "en_curso": _resumen_en_curso(
                    {
                        event_id: evento
                        for event_id, evento in eventos_c2.items()
                        if event_id in set(grupos["c2"]["candidato_en_curso"])
                    }
                ),
                "near_miss": _resumen_near_miss(
                    {
                        event_id: evento
                        for event_id, evento in eventos_c2.items()
                        if event_id in set(grupos["c2"]["sin_candidato_geometria"])
                    }
                ),
                "controls": {
                    event_id: evento["control"]
                    for event_id, evento in eventos_c2.items()
                    if "control" in evento
                },
            },
            "trunk20_c8gap": {
                "en_curso": _resumen_en_curso(
                    {
                        event_id: evento
                        for event_id, evento in eventos_trunk20.items()
                        if event_id in set(grupos["trunk20_c8gap"]["candidato_en_curso"])
                    }
                ),
                "near_miss": _resumen_near_miss(
                    {
                        event_id: evento
                        for event_id, evento in eventos_trunk20.items()
                        if event_id
                        in set(grupos["trunk20_c8gap"]["sin_candidato_geometria"])
                    }
                ),
                "controls": {
                    event_id: evento["control"]
                    for event_id, evento in eventos_trunk20.items()
                    if "control" in evento
                },
            },
        },
        "records": {
            "c2": {
                "en_curso": {
                    event_id: evento["en_curso"]
                    for event_id, evento in eventos_c2.items()
                    if "en_curso" in evento
                },
                "near_miss": {
                    event_id: evento["near_miss"]
                    for event_id, evento in eventos_c2.items()
                    if "near_miss" in evento
                },
            },
            "trunk20_c8gap": {
                "en_curso": {
                    event_id: evento["en_curso"]
                    for event_id, evento in eventos_trunk20.items()
                    if "en_curso" in evento
                },
                "near_miss": {
                    event_id: evento["near_miss"]
                    for event_id, evento in eventos_trunk20.items()
                    if "near_miss" in evento
                },
            },
        },
    }

    # Controles agregados.
    for perfil in ("c2", "trunk20_c8gap"):
        duraciones = [
            duracion
            for control in partes["per_profile"][perfil]["controls"].values()
            for duracion in control["durations_s"]
        ]
        partes["per_profile"][perfil]["controls_summary"] = {
            "n_events": len(partes["per_profile"][perfil]["controls"]),
            "n_confirmed_instances": len(duraciones),
            "median_activation_to_confirmation_s": _round(_median(duraciones)),
            "durations_s": [_round(d) for d in duraciones],
        }

    # Parte C: propuestas sobre los 652 binarios.
    propuestas_binarias = {
        event_id: evento
        for event_id, evento in pasada_trunk20["proposals"].items()
        if evento["label"] != "mixed"
    }
    parte_c = {
        "profile": "trunk20_c8gap",
        "n_binary_events": len(propuestas_binarias),
        **_agregar_propuestas(
            propuestas_binarias, _fn_por_causa(s41_clasif, "trunk20_c8gap")
        ),
        "per_event": {
            event_id: {
                "label": evento["label"],
                "predicted": int(bool(evento["predicted"])),
                "motor_activated": int(bool(evento["motor_activated"])),
                "counts": evento["counts"],
            }
            for event_id, evento in sorted(propuestas_binarias.items())
        },
    }

    checks = _autocheck(fn_ids, confusion_trunk20, determinismo)
    duracion_total = time.perf_counter() - inicio_total
    payload = {
        "metadata": {
            "phase": "S45-F1",
            "description": (
                "Medicion frame-a-frame: deficit en FN candidato_en_curso, near-miss en FN "
                "sin_candidato_geometria y propuestas P1-P3 sobre los 652 binarios."
            ),
            "cache_id": CACHE_ID,
            "cache_split": SPLIT,
            "n_events": N_EVENTS,
            "n_binary_events": N_BINARY,
            "n_mixed_events": N_MIXED,
            "profiles": {
                nombre: {"overlay": overlay, "description": descripcion}
                for nombre, (overlay, descripcion) in PERFILES.items()
            },
            "proposal_definitions": {
                "P1": (
                    f"descenso de cadera >= {P1_DESCENT_TORSO} x torso en ventana "
                    f"{P1_WINDOW_S}s, sostenido >= {P1_MIN_SUSTAINED_FRAMES} frames consecutivos"
                ),
                "P2": (
                    f"trunk < {P2_HORIZONTAL_TRUNK_DEG} deg con trunk > {P2_PRIOR_TRUNK_DEG} "
                    f"deg en los {P2_PRIOR_S}s previos"
                ),
                "P3": (
                    f"descenso >= {P3_DESCENT_TORSO} x torso en {P1_WINDOW_S}s seguido en "
                    f"<= {P3_SEQ_S}s por frame horizontal (< {P2_HORIZONTAL_TRUNK_DEG} deg)"
                ),
                "bands": "P1/P3 con coeficiente de descenso x0.85 / x1.00 / x1.15",
                "unit": "propuesta = episodio (flanco de subida), no frame",
            },
            "confirmation_rule": _regla_confirmacion(),
            "helper_provenance": list(HELPER_PROVENANCE),
            "controls_tp_selection": {
                "rule": (
                    "TP (caida, predicted=1) con candidato_en_curso en el histograma de S41, "
                    "hasta 10 por perfil, ordenados por event_id"
                ),
                "ids": controles,
            },
            "limitations": _limitations(),
            "environment": _entorno(),
        },
        "self_checks": checks,
        "timing_s": {
            "pass_trunk20_all_events": pasada_trunk20["seconds"],
            "pass_c2_subset": pasada_c2["seconds"],
            "total": round(duracion_total, 3),
            "budget": 600.0,
        },
        "counters": {
            "trunk20_c8gap": pasada_trunk20["counters"],
            "c2": pasada_c2["counters"],
        },
        "part_a_b": partes,
        "part_c": parte_c,
        "confusion_control_trunk20": {
            "expected": {**ESPERADO_CONFUSION["trunk20_c8gap"], "mixed": N_MIXED},
            "obtained": confusion_trunk20,
        },
    }
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"payload -> {args.salida}")
    print(
        f"total {duracion_total:.1f}s | autochecks ok={checks['all_ok']} | "
        f"confusion trunk20 {confusion_trunk20}"
    )
    if not checks["all_ok"]:
        print("AUTOCHECK MISMATCH: revisar self_checks antes de usar el payload.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
