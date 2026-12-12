"""S41/F1: causal replay SUMMARY records for the four rule profiles.

Replays the definitive train cache (read-only) with the S25 trace generator
(``trazar_evento``, the exact record stream ``trazar_cache`` serializes as
per-event JSONL) for four profiles and aggregates one summary per event and
profile. No raw JSONL is persisted: the records are aggregated in memory so
the only write is the summary payload. No cause label is assigned (the
taxonomy belongs to F1b).

Profiles (exact overlays, applied over ``configs/visor_prueba.json``):

* ``c2``: no overlay; the visor config is the C2 anchor (lying trunk 25 deg,
  bbox aspect 0.8, min motion window 100 ms, ...).
* ``c8gap``: ``_C8GAP`` from ``experiments/s29/permanencia_s29.py:35-46``.
* ``shift20``: ``_C8GAP`` + ``tracking.max_center_shift=2.0``. This is the
  ``shift20`` entry of ``experiments/s29/salidas/recalibracion_s29.json``
  (resultados[20]), the configuration that produced the expected control
  360/52/33/207; shift20 is NOT applied over C2.
* ``trunk20_c8gap``: ``_C8GAP`` + ``posture.lying_trunk_min_deg=20``
  (``c8gap_trunk20`` in ``permanencia_s29.py``).

Mandatory control: event-level confusion over the 652 binary events must
match exactly (TP/FP/FN/TN):

    c2 352/47/41/212, c8gap 359/52/34/207,
    shift20 360/52/33/207, trunk20_c8gap 363/57/30/202

Predicted follows the primary criterion (any frame whose top-level
``update.fall.event`` is set, as in S26); the any-track criterion is also
recorded per event for audit. On any mismatch the payload is still written
with ``control: "MISMATCH"`` and the script exits nonzero.

The benchmark runs first (5 events, C2 overlay, evenly spaced over the
sorted cache order) and the total for 670 events x 4 profiles is
extrapolated; if it exceeds the budget (default 25 min) the script stops
without replaying and writes the measured numbers.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    $env:CUDA_VISIBLE_DEVICES=''
    C:\\Users\\mikel\\anaconda3\\envs\\pia-gpu\\python.exe -B experiments/s41/replay_resumenes_s41.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.trazar_cache_tracks import (  # noqa: E402
    motor_con_overlay,
    trazar_evento,
)
from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTOS_ESPERADOS = 670
N_BINARIOS_ESPERADOS = 652
N_MIXED_ESPERADOS = 18

SALIDA_JSON_DEFAULT = (
    ROOT / "experiments" / "s41" / "salidas" / "replay_resumenes_s41.json"
)
PRESUPUESTO_S_DEFAULT = 25 * 60.0
BENCHMARK_N_DEFAULT = 5

# Overlays copied verbatim from experiments/s29/permanencia_s29.py:35-49.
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
_SHIFT20: dict[str, Any] = {"tracking": {"max_center_shift": 2.0}}


def _fusionar(*overlays: Mapping[str, Any]) -> dict[str, Any]:
    """Merge overlays section-wise (same semantics as
    ``experiments/s27/variantes_s27.py:125-130``)."""
    fusion: dict[str, Any] = {}
    for overlay in overlays:
        for seccion, campos in overlay.items():
            fusion.setdefault(seccion, {}).update(campos)
    return fusion


PERFILES: tuple[tuple[str, dict[str, Any], str], ...] = (
    (
        "c2",
        {},
        "visor config (configs/visor_prueba.json): C2 anchor "
        "(lying trunk 25 deg, bbox aspect 0.8, min motion window 100 ms)",
    ),
    (
        "c8gap",
        dict(_C8GAP),
        "c8gap base (permanencia_s29.py:35-46): side-conflict lying, "
        "transition sequence, max_gap 750 ms",
    ),
    (
        "shift20",
        _fusionar(_C8GAP, _SHIFT20),
        "c8gap + tracking.max_center_shift=2.0 "
        "(recalibracion_s29.json resultados[20] 'shift20')",
    ),
    (
        "trunk20_c8gap",
        _fusionar(_C8GAP, _TRUNK20),
        "c8gap + posture.lying_trunk_min_deg=20 (c8gap_trunk20)",
    ),
)

# Expected event-level confusion (TP/FP/FN/TN) over the 652 binary events.
ESPERADO: dict[str, dict[str, int]] = {
    "c2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212},
    "c8gap": {"tp": 359, "fp": 52, "fn": 34, "tn": 207},
    "shift20": {"tp": 360, "fp": 52, "fn": 33, "tn": 207},
    "trunk20_c8gap": {"tp": 363, "fp": 57, "fn": 30, "tn": 202},
}

_FLAG_FIELDS = (
    "descent_fired",
    "shoulder_speed_fired",
    "trunk_rotation_fired",
    "compression_fired",
    "posture_cue_fired",
)
# (name, value field, threshold field) - only pairs exposed by CandidateTrace.
_MARGIN_PAIRS = (
    ("descent", "descent_ratio", "min_descent_ratio"),
    ("shoulder_speed", "shoulder_speed_ratio", "min_shoulder_speed_ratio_per_s"),
    ("trunk_rotation", "trunk_rotation_deg", "min_trunk_rotation_deg"),
    ("compression", "compression_ratio", "min_compression_ratio"),
)


def _outcome(trace: Mapping[str, Any]) -> str:
    value = trace.get("candidate_outcome")
    return "none" if value is None else str(value)


def _label_binaria(label: str) -> str:
    if label == "fall":
        return "caida"
    if label == "mixed":
        return "mixed"
    return "adl"


def resumir_evento(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    motor_factory,
) -> dict[str, Any]:
    """Aggregate one event's trace records into a summary.

    Candidate statistics (``n_candidatos``, ``n_confirmados``,
    ``candidate_outcome``, flags, margins, pose gaps) use the track and
    absent_track traces; the frame-level trace of the primary track is
    counted separately in ``frame_candidate_outcome`` to avoid double
    counting.
    """
    n_frames = 0
    n_frames_con_deteccion = 0
    n_frames_con_track = 0
    predicted = False
    predicted_any_track = False
    n_candidatos = 0
    n_confirmados = 0
    outcomes: Counter[str] = Counter()
    frame_outcomes: Counter[str] = Counter()
    flags_true = {flag: 0 for flag in _FLAG_FIELDS}
    flags_evaluated = {flag: 0 for flag in _FLAG_FIELDS}
    margins = {
        name: {"n": 0, "min_margin": None} for name, _, _ in _MARGIN_PAIRS
    }
    pose_gap_starts: set[int] = set()
    max_pose_gap_ns = 0

    for record in trazar_evento(header, frames, motor_factory):
        kind = record["record_kind"]
        if kind == "frame":
            n_frames += 1
            if record["n_detections_raw"] > 0:
                n_frames_con_deteccion += 1
            if record["n_tracks_present"] > 0:
                n_frames_con_track += 1
            if record["fall_primario_evento"]:
                predicted = True
            frame_trace = record["fall_primario_candidate_trace"]
            if frame_trace is not None:
                frame_outcomes[_outcome(frame_trace)] += 1
            continue
        if kind == "track" and record["fall_event_ns"] is not None:
            predicted_any_track = True
        trace = record["fall_candidate_trace"]
        if trace is None:
            continue
        outcome = _outcome(trace)
        outcomes[outcome] += 1
        n_candidatos += 1
        if outcome == "confirmado":
            n_confirmados += 1
        for flag in _FLAG_FIELDS:
            value = trace.get(flag)
            if value is True:
                flags_true[flag] += 1
            if value is not None:
                flags_evaluated[flag] += 1
        for name, value_field, threshold_field in _MARGIN_PAIRS:
            value = trace.get(value_field)
            threshold = trace.get(threshold_field)
            if value is None or threshold is None:
                continue
            margin = float(value) - float(threshold)
            stats = margins[name]
            stats["n"] += 1
            if stats["min_margin"] is None or margin < stats["min_margin"]:
                stats["min_margin"] = round(margin, 6)
        gap_start = trace.get("pose_gap_start_ns")
        if gap_start is not None:
            pose_gap_starts.add(int(gap_start))
            max_pose_gap_ns = max(
                max_pose_gap_ns, int(record["timestamp_ns"]) - int(gap_start)
            )

    label = str(header.get("label") or "")
    return {
        "event_id": str(header["event_id"]),
        "dataset": str(header.get("dataset") or "unknown"),
        "group": header.get("group"),
        "subject": header.get("subject"),
        "label": label,
        "label_binaria": _label_binaria(label),
        "predicted": int(predicted),
        "predicted_any_track": int(predicted_any_track),
        "n_frames": n_frames,
        "n_frames_con_deteccion": n_frames_con_deteccion,
        "n_frames_con_track": n_frames_con_track,
        "frac_deteccion": (
            round(n_frames_con_deteccion / n_frames, 6) if n_frames else 0.0
        ),
        "n_candidatos": n_candidatos,
        "n_confirmados": n_confirmados,
        "candidate_outcome": dict(sorted(outcomes.items())),
        "frame_candidate_outcome": dict(sorted(frame_outcomes.items())),
        "pose_gaps": {
            "n_gaps": len(pose_gap_starts),
            "max_gap_s": (
                round(max_pose_gap_ns / 1e9, 6) if pose_gap_starts else None
            ),
        },
        "flags_true": flags_true,
        "flags_evaluated": flags_evaluated,
        "margins": margins,
    }


def calcular_metricas(resumenes: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Event-level confusion; ``mixed`` excluded from TP/FP/FN/TN (as S26)."""
    tp = fp = fn = tn = mixed = n_fall = n_adl = 0
    for resumen in resumenes:
        etiqueta = str(resumen["label"])
        predicho = bool(resumen["predicted"])
        if etiqueta == "mixed":
            mixed += 1
        elif etiqueta == "fall":
            n_fall += 1
            if predicho:
                tp += 1
            else:
                fn += 1
        else:
            n_adl += 1
            if predicho:
                fp += 1
            else:
                tn += 1
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "mixed": mixed,
        "n_fall": n_fall,
        "n_adl": n_adl,
    }


def _ids_muestreados(
    resumenes: Sequence[Mapping[str, Any]],
    referencia: Sequence[Mapping[str, Any]] | None,
    limite: int = 20,
) -> list[str]:
    """Sample of event ids that explain a control mismatch.

    Other profiles are diffed against the C2 predictions; C2 has no
    reference, so its sample lists false negatives and false positives.
    """
    if referencia is not None:
        ref = {str(r["event_id"]): bool(r["predicted"]) for r in referencia}
        ids = [
            str(r["event_id"])
            for r in resumenes
            if ref.get(str(r["event_id"])) != bool(r["predicted"])
        ]
    else:
        ids = [
            str(r["event_id"])
            for r in resumenes
            if (r["label"] == "fall" and not r["predicted"])
            or (r["label"] not in ("fall", "mixed") and r["predicted"])
        ]
    return ids[:limite]


def _benchmark_c2(
    rutas: Sequence[Path], n_eventos: int
) -> dict[str, Any]:
    """Time the C2 replay on ``n_eventos`` evenly spaced cache events."""
    n_eventos = max(1, min(n_eventos, len(rutas)))
    if n_eventos == 1:
        indices = [0]
    else:
        indices = sorted(
            {
                round(i * (len(rutas) - 1) / (n_eventos - 1))
                for i in range(n_eventos)
            }
        )
    seleccion = [rutas[i] for i in indices]
    motor_factory = lambda: motor_con_overlay({})  # noqa: E731
    detalle = []
    inicio = time.perf_counter()
    for ruta in seleccion:
        t0 = time.perf_counter()
        header, frames = _read_event_cache(ruta, cache_id=CACHE_ID, split=SPLIT)
        resumen = resumir_evento(header, frames, motor_factory)
        detalle.append(
            {
                "event_id": resumen["event_id"],
                "n_frames": resumen["n_frames"],
                "seconds": round(time.perf_counter() - t0, 4),
            }
        )
    total_s = time.perf_counter() - inicio
    por_evento_s = total_s / len(seleccion)
    extrapolado_s = por_evento_s * N_EVENTOS_ESPERADOS * len(PERFILES)
    return {
        "profile": "c2",
        "n_events": len(seleccion),
        "selection": "evenly spaced over sorted cache order",
        "events": detalle,
        "total_s": round(total_s, 4),
        "per_event_s": round(por_evento_s, 4),
        "extrapolated_total_s": round(extrapolado_s, 1),
        "extrapolation": f"per_event_s x {N_EVENTOS_ESPERADOS} events x {len(PERFILES)} profiles",
    }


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


def _esquema_resumen() -> dict[str, str]:
    return {
        "event_id": "cache event id",
        "dataset": "header.dataset",
        "group": "header.group",
        "subject": "header.subject",
        "label": "header.label verbatim (fall / not_fallen / mixed)",
        "label_binaria": "caida (fall) / adl (not_fallen) / mixed",
        "predicted": "1 if any frame top-level update.fall.event is set (primary criterion, as S26)",
        "predicted_any_track": "1 if any track record has fall_event_ns (any-track criterion)",
        "n_frames": "frame records",
        "n_frames_con_deteccion": "frames with n_detections_raw > 0",
        "n_frames_con_track": "frames with n_tracks_present > 0",
        "frac_deteccion": "n_frames_con_deteccion / n_frames",
        "n_candidatos": "track + absent_track records with a non-null candidate trace",
        "n_confirmados": "subset of n_candidatos with candidate_outcome == 'confirmado'",
        "candidate_outcome": "histogram outcome -> count over track + absent_track traces",
        "frame_candidate_outcome": "histogram outcome -> count over frame-level primary traces",
        "pose_gaps": "n_gaps = distinct pose_gap_start_ns values; max_gap_s = max(timestamp_ns - pose_gap_start_ns)/1e9 over trace records (null when no gap is traced)",
        "flags_true": "count of True per tri-state fired flag over track + absent_track traces",
        "flags_evaluated": "count of non-None per tri-state fired flag",
        "margins": "per pair: n comparable records and min(value - threshold), rounded to 6 decimals",
    }


def _escribir_payload(payload: Mapping[str, Any], salida: Path) -> None:
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _autocheck(controles: Mapping[str, Mapping[str, Any]]) -> None:
    """Assert the control invariants when every control holds."""
    if not all(control["ok"] for control in controles.values()):
        return
    for nombre, control in controles.items():
        obtenido = control["obtained"]
        esperado = control["expected"]
        assert all(obtenido[k] == esperado[k] for k in ("tp", "fp", "fn", "tn")), nombre
        assert obtenido["mixed"] == N_MIXED_ESPERADOS, nombre
        assert (
            sum(obtenido[k] for k in ("tp", "fp", "fn", "tn"))
            == N_BINARIOS_ESPERADOS
        ), nombre
    print("self-check OK: every profile reproduces its expected confusion exactly")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S41/F1: replay the four rule profiles on the train cache and "
            "write per-event summary records (no cause labels)."
        )
    )
    parser.add_argument("--benchmark-n", type=int, default=BENCHMARK_N_DEFAULT)
    parser.add_argument("--presupuesto-s", type=float, default=PRESUPUESTO_S_DEFAULT)
    parser.add_argument("--salida", type=Path, default=SALIDA_JSON_DEFAULT)
    args = parser.parse_args(argv)
    if args.benchmark_n < 1:
        parser.error("--benchmark-n debe ser >= 1")

    cache_dir = CACHE_ROOT / CACHE_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {cache_dir} "
            f"y hay {len(rutas)}",
            file=sys.stderr,
        )
        return 1

    print(f"cache: {cache_dir} ({len(rutas)} events)")
    benchmark = _benchmark_c2(rutas, args.benchmark_n)
    print(
        f"benchmark C2: {benchmark['n_events']} events, "
        f"{benchmark['total_s']}s total, {benchmark['per_event_s']}s/event, "
        f"extrapolated {benchmark['extrapolated_total_s']}s for 670x4 "
        f"(budget {args.presupuesto_s}s)"
    )
    payload: dict[str, Any] = {
        "metadata": {
            "phase": "S41-F1",
            "description": (
                "Causal replay summaries of the four rule profiles on the "
                "definitive train cache; no cause classification (F1b)."
            ),
            "cache_id": CACHE_ID,
            "cache_split": SPLIT,
            "n_events": len(rutas),
            "n_binary_events": N_BINARIOS_ESPERADOS,
            "n_mixed_events": N_MIXED_ESPERADOS,
            "profiles": {
                nombre: {"overlay": overlay, "description": descripcion}
                for nombre, overlay, descripcion in PERFILES
            },
            "control_expected": ESPERADO,
            "schema_resumen": _esquema_resumen(),
            "margin_fields_used": {
                name: [value_field, threshold_field]
                for name, value_field, threshold_field in _MARGIN_PAIRS
            },
            "margin_fields_not_used": {
                "recumbent_min_descent_ratio": (
                    "threshold exposed by the trace, but the trace does not "
                    "say which path applied; pairing it with descent_ratio "
                    "would invent a field"
                )
            },
            "raw_traces": (
                "not persisted: trazar_evento records are aggregated in "
                "memory; trazar_cache would serialize them as per-event JSONL"
            ),
            "environment": _entorno(),
        },
        "benchmark": benchmark,
    }

    if benchmark["extrapolated_total_s"] > args.presupuesto_s:
        payload["decision"] = "STOP_BENCHMARK_OVER_BUDGET"
        _escribir_payload(payload, args.salida)
        print(
            "STOP: extrapolated replay exceeds the budget; no profile was "
            f"replayed. Payload written to {args.salida}"
        )
        return 3

    resumenes_por_perfil: dict[str, list[dict[str, Any]]] = {}
    tiempos: dict[str, float] = {}
    for nombre, overlay, _descripcion in PERFILES:
        motor_factory = lambda overlay=overlay: motor_con_overlay(overlay)  # noqa: E731
        inicio = time.perf_counter()
        resumenes = []
        for ruta in rutas:
            header, frames = _read_event_cache(
                ruta, cache_id=CACHE_ID, split=SPLIT
            )
            resumenes.append(resumir_evento(header, frames, motor_factory))
        tiempos[nombre] = round(time.perf_counter() - inicio, 3)
        resumenes_por_perfil[nombre] = resumenes
        metricas = calcular_metricas(resumenes)
        esperado = ESPERADO[nombre]
        ok = all(metricas[k] == v for k, v in esperado.items()) and (
            metricas["mixed"] == N_MIXED_ESPERADOS
        )
        print(
            f"{nombre:15s} TP{metricas['tp']} FP{metricas['fp']} "
            f"FN{metricas['fn']} TN{metricas['tn']} mixed{metricas['mixed']} "
            f"({tiempos[nombre]}s) {'OK' if ok else 'MISMATCH'}"
        )

    controles: dict[str, Any] = {}
    referencia_c2 = resumenes_por_perfil["c2"]
    for nombre, _overlay, _descripcion in PERFILES:
        resumenes = resumenes_por_perfil[nombre]
        metricas = calcular_metricas(resumenes)
        esperado = ESPERADO[nombre]
        obtenido = {k: metricas[k] for k in ("tp", "fp", "fn", "tn", "mixed")}
        ok = all(metricas[k] == v for k, v in esperado.items()) and (
            metricas["mixed"] == N_MIXED_ESPERADOS
        )
        control: dict[str, Any] = {
            "expected": {**esperado, "mixed": N_MIXED_ESPERADOS},
            "obtained": obtenido,
            "ok": ok,
        }
        if not ok:
            control["mismatch_ids_sample"] = _ids_muestreados(
                resumenes,
                None if nombre == "c2" else referencia_c2,
            )
        controles[nombre] = control

    payload["control"] = (
        "OK" if all(c["ok"] for c in controles.values()) else "MISMATCH"
    )
    payload["controls"] = controles
    payload["timings_s"] = tiempos
    payload["resumenes"] = resumenes_por_perfil
    _escribir_payload(payload, args.salida)
    print(f"payload -> {args.salida}")

    if payload["control"] != "OK":
        print(
            "CONTROL MISMATCH: replay is not equivalent to the reference; "
            "no classification should be built on it.",
            file=sys.stderr,
        )
        return 2
    _autocheck(controles)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
