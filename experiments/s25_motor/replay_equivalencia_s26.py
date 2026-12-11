"""S26/T48 Wave 3: full-cache equivalence replay of the Wave 2 tracing.

Replays all 670 definitive-cache train events (read-only, strict
``_read_event_cache``) TWICE with the instrumented motor code:

* ``BASE``: settings loaded from the Wave 0 snapshot
  ``configs/visor_base_definitivo.json`` — never from
  ``configs/visor_prueba.json`` (Wave 4 will flip the latter to C2).
* ``C2``: the same snapshot base plus ``OVERLAY_C2`` (lying trunk
  25 deg, bbox aspect 0.8, min motion window 100 ms), applied with
  ``dataclasses.replace`` per section over the snapshot-loaded settings
  using the same unknown-section/field validation as
  ``configuracion_con_overlay`` in ``trazar_cache_tracks.py`` — but
  WITHOUT reading ``configs/visor_prueba.json``. Building C2 this way
  keeps the script correct after Wave 4 adopts C2 in the visor config.

Each event gets a fresh ``ShadowRuleEngine`` and ``session_id`` equal to
the event id; detections come from ``_detection_from_record``. Predicted
(primary criterion) = ANY frame whose top-level ``update.fall.event``
is not None. The replay does NOT stop at the first confirming frame:
the instrumentation presence check (counts of frames/tracks with a
non-null ``candidate_trace`` per config) needs the full pass, and the
criterion is monotone so continuing changes no metric.

HARD GATE: BASE must reproduce TP341/FP58/FN52/TN201/mixed18 and C2
TP352/FP47/FN41/TN212/mixed18 EXACTLY. On any mismatch the JSON is
still written with the actuals and ``gate`` flags false, and the script
exits nonzero; nothing is tuned to force a match. The trace-presence
check (at least one ``confirmado`` trace per config) is recorded in
metadata and is not part of the gate, but a missing trace also exits
nonzero.

Events are replayed in parallel (``ProcessPoolExecutor`` over events,
``--workers`` default 4) in the deterministic order of a sorted
``rglob`` over the cache split, as in the O4 sweep.

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s25_motor/replay_equivalencia_s26.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from entrega_v2.reglas.configuracion import (  # noqa: E402
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
    load_shadow_rule_settings,
)
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
CACHE_DIR = CACHE_ROOT / CACHE_ID / "train"
SPLIT = "train"
N_EVENTOS_ESPERADOS = 670

SNAPSHOT_PATH = ROOT / "configs" / "visor_base_definitivo.json"
SALIDA_JSON_DEFAULT = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "replay_equivalencia_s26.json"
)

OVERLAY_C2: dict[str, Any] = {
    "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
    "fall": {"min_motion_window_ns": 100_000_000},
}

ESPERADO_POR_CONFIG: dict[str, dict[str, int]] = {
    "BASE": {"tp": 341, "fp": 58, "fn": 52, "tn": 201, "mixed": 18},
    "C2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18},
}
CLAVES_GATE = ("tp", "fp", "fn", "tn", "mixed")

_SECTION_TYPES = {
    "posture": PostureRuleSettings,
    "tracking": TrackingRuleSettings,
    "stabilization": StabilizationRuleSettings,
    "fall": FallRuleSettings,
}


def cargar_settings_base(
    ruta_snapshot: str | Path = SNAPSHOT_PATH,
) -> ShadowRuleSettings:
    """BASE settings from the Wave 0 snapshot file (never the visor)."""
    return load_shadow_rule_settings(ruta_snapshot)


def aplicar_overlay_sobre_base(
    base: ShadowRuleSettings, overlay: Mapping[str, Any] | None
) -> ShadowRuleSettings:
    """Validated per-section overlay over ``base`` (same semantics as
    ``configuracion_con_overlay``, but starting from the given base
    settings instead of loading ``configs/visor_prueba.json``)."""
    if overlay is None:
        overlay = {}
    if not isinstance(overlay, Mapping):
        raise ValueError("el overlay debe ser un objeto JSON")
    unknown_sections = set(overlay) - set(_SECTION_TYPES)
    if unknown_sections:
        raise ValueError(
            "secciones desconocidas en configuración del motor: "
            + ", ".join(sorted(unknown_sections))
        )
    updates = {}
    for section in _SECTION_TYPES:
        section_values = overlay.get(section, {})
        if not isinstance(section_values, Mapping):
            raise ValueError(f"{section} debe ser un objeto")
        known_fields = {item.name for item in fields(_SECTION_TYPES[section])}
        unknown_fields = set(section_values) - known_fields
        if unknown_fields:
            raise ValueError(
                f"parámetros desconocidos en {section}: "
                + ", ".join(sorted(unknown_fields))
            )
        if section_values:
            updates[section] = replace(
                getattr(base, section), **dict(section_values)
            )
    return replace(base, **updates) if updates else base


def configuracion_c2_desde_snapshot(
    base_snapshot: ShadowRuleSettings,
) -> ShadowRuleSettings:
    """C2 settings: snapshot BASE plus ``OVERLAY_C2`` via dataclass replace.

    Deliberately does not read ``configs/visor_prueba.json`` (which
    ``configuracion_con_overlay`` loads), so this stays correct after
    Wave 4 adopts C2 in the visor config.
    """
    return aplicar_overlay_sobre_base(base_snapshot, OVERLAY_C2)


def _f_puntuacion(precision: float, recall: float, beta: float) -> float:
    denominador = beta * beta * precision + recall
    if denominador <= 0:
        return 0.0
    return (1.0 + beta * beta) * precision * recall / denominador


def calcular_metricas(
    etiquetas: Sequence[str], predicciones: Sequence[bool]
) -> dict[str, Any]:
    """Event-level confusion + derived rates; ``mixed`` excluded from TP/FP/FN/TN."""
    if len(etiquetas) != len(predicciones):
        raise ValueError("etiquetas y predicciones deben tener la misma longitud")
    tp = fp = fn = tn = mixed = 0
    for etiqueta, predicho in zip(etiquetas, predicciones):
        if etiqueta == "mixed":
            mixed += 1
        elif etiqueta == "fall":
            if predicho:
                tp += 1
            else:
                fn += 1
        elif predicho:
            fp += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "mixed": mixed,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": _f_puntuacion(precision, recall, 1.0),
        "f2": _f_puntuacion(precision, recall, 2.0),
        "f3": _f_puntuacion(precision, recall, 3.0),
    }


def evaluar_gate(
    metricas_base: Mapping[str, Any] | None,
    metricas_c2: Mapping[str, Any] | None,
) -> dict[str, bool]:
    """Exact-match gate: counts (tp/fp/fn/tn/mixed) vs ``ESPERADO_POR_CONFIG``."""

    def coincide(metricas: Mapping[str, Any] | None, esperado: Mapping[str, int]) -> bool:
        return metricas is not None and all(
            metricas.get(clave) == esperado[clave] for clave in CLAVES_GATE
        )

    base_exacta = coincide(metricas_base, ESPERADO_POR_CONFIG["BASE"])
    c2_exacta = coincide(metricas_c2, ESPERADO_POR_CONFIG["C2"])
    return {
        "base_exacta": base_exacta,
        "c2_exacta": c2_exacta,
        "supera": base_exacta and c2_exacta,
    }


def reproducir_evento(
    ruta: str | Path,
    settings: ShadowRuleSettings,
    *,
    cache_id: str = CACHE_ID,
    split: str = SPLIT,
) -> dict[str, Any]:
    """Replay one cached event through a fresh engine.

    ``predicted`` follows the primary criterion (ANY frame with
    top-level ``update.fall.event`` set). All frames are consumed (no
    early stop) so the candidate-trace presence counts are complete.
    """
    header, frames = _read_event_cache(Path(ruta), cache_id=cache_id, split=split)
    event_id = str(header["event_id"])
    engine = ShadowRuleEngine(settings=settings)
    predicted = False
    n_frame_traces = 0
    n_track_traces = 0
    n_frame_confirmado = 0
    n_track_confirmado = 0
    for frame in frames:
        detecciones = tuple(
            _detection_from_record(record)
            for record in (frame.get("detections") or [])
        )
        update = engine.update(
            detecciones,
            event_ns=frame["timestamp_ns"],
            session_id=event_id,
        )
        if update.fall.event is not None:
            predicted = True
        trace = update.fall.candidate_trace
        if trace is not None:
            n_frame_traces += 1
            if trace.candidate_outcome == "confirmado":
                n_frame_confirmado += 1
        for track in update.tracks:
            track_trace = track.fall.candidate_trace
            if track_trace is not None:
                n_track_traces += 1
                if track_trace.candidate_outcome == "confirmado":
                    n_track_confirmado += 1
    return {
        "event_id": event_id,
        "label": str(header.get("label") or ""),
        "dataset": str(header.get("dataset") or "unknown"),
        "predicted": predicted,
        "n_frames": len(frames),
        "n_frame_traces_no_null": n_frame_traces,
        "n_track_traces_no_null": n_track_traces,
        "n_frame_confirmado": n_frame_confirmado,
        "n_track_confirmado": n_track_confirmado,
    }


def _tarea_replay(tarea: tuple[str, ShadowRuleSettings]) -> dict[str, Any]:
    """Top-level worker wrapper (picklable under spawn)."""
    ruta, settings = tarea
    return reproducir_evento(ruta, settings)


def replay_configuracion(
    rutas: Sequence[Path], settings: ShadowRuleSettings, workers: int
) -> tuple[list[dict[str, Any]], float]:
    """Replay every event once; results stay aligned with ``rutas`` order."""
    inicio = time.perf_counter()
    tareas = [(str(ruta), settings) for ruta in rutas]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        resultados = list(pool.map(_tarea_replay, tareas))
    return resultados, time.perf_counter() - inicio


def _resumir_configuracion(
    resultados: Sequence[Mapping[str, Any]], wall_s: float
) -> dict[str, Any]:
    etiquetas = [str(r["label"]) for r in resultados]
    predicciones = [bool(r["predicted"]) for r in resultados]
    resumen = calcular_metricas(etiquetas, predicciones)

    por_dataset_pares: dict[str, tuple[list[str], list[bool]]] = {}
    for resultado in resultados:
        par = por_dataset_pares.setdefault(str(resultado["dataset"]), ([], []))
        par[0].append(str(resultado["label"]))
        par[1].append(bool(resultado["predicted"]))
    resumen["por_dataset"] = {
        dataset: calcular_metricas(ets, preds)
        for dataset, (ets, preds) in sorted(por_dataset_pares.items())
    }

    n_frame_traces = sum(int(r["n_frame_traces_no_null"]) for r in resultados)
    n_track_traces = sum(int(r["n_track_traces_no_null"]) for r in resultados)
    n_frame_confirmado = sum(int(r["n_frame_confirmado"]) for r in resultados)
    n_track_confirmado = sum(int(r["n_track_confirmado"]) for r in resultados)
    resumen["n_traces_no_null"] = n_frame_traces + n_track_traces
    resumen["n_frame_traces_no_null"] = n_frame_traces
    resumen["n_track_traces_no_null"] = n_track_traces
    resumen["n_frame_confirmado"] = n_frame_confirmado
    resumen["n_track_confirmado"] = n_track_confirmado
    resumen["n_confirmado"] = n_frame_confirmado + n_track_confirmado
    resumen["wall_s"] = wall_s
    return resumen


def _sha256_fichero(ruta: Path) -> str:
    digest = hashlib.sha256()
    digest.update(ruta.read_bytes())
    return digest.hexdigest()


def _instrumentacion_de(resumen: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "n_traces_no_null": resumen["n_traces_no_null"],
        "n_frame_traces_no_null": resumen["n_frame_traces_no_null"],
        "n_track_traces_no_null": resumen["n_track_traces_no_null"],
        "n_confirmado": resumen["n_confirmado"],
        "n_frame_confirmado": resumen["n_frame_confirmado"],
        "n_track_confirmado": resumen["n_track_confirmado"],
        "hay_confirmado": resumen["n_confirmado"] > 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S26/T48 Oleada 3: replay completo de equivalencia BASE (snapshot) "
            "y C2 (overlay sobre el snapshot) sobre la caché definitiva train. "
            "Puerta dura: BASE TP341/FP58/FN52/TN201/mixed18 y C2 "
            "TP352/FP47/FN41/TN212/mixed18 exactos o salida no cero."
        )
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="procesos en paralelo sobre eventos (defecto: 4)",
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=SALIDA_JSON_DEFAULT,
        help=f"JSON de salida (defecto: {SALIDA_JSON_DEFAULT})",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers debe ser >= 1")

    if not SNAPSHOT_PATH.is_file():
        print(f"ERROR: snapshot BASE ausente: {SNAPSHOT_PATH}", file=sys.stderr)
        return 1
    rutas = sorted(CACHE_DIR.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {CACHE_DIR} "
            f"y hay {len(rutas)}; replay abortado.",
            file=sys.stderr,
        )
        return 1

    base_settings = cargar_settings_base()
    c2_settings = configuracion_c2_desde_snapshot(base_settings)

    inicio_total = time.perf_counter()
    resultados_base, wall_base = replay_configuracion(
        rutas, base_settings, args.workers
    )
    resultados_c2, wall_c2 = replay_configuracion(
        rutas, c2_settings, args.workers
    )
    wall_total = time.perf_counter() - inicio_total

    resumen_base = _resumir_configuracion(resultados_base, wall_base)
    resumen_c2 = _resumir_configuracion(resultados_c2, wall_c2)
    gate = evaluar_gate(resumen_base, resumen_c2)

    event_ids_base = [str(r["event_id"]) for r in resultados_base]
    event_ids_c2 = [str(r["event_id"]) for r in resultados_c2]
    if event_ids_base != event_ids_c2:
        print(
            "ERROR: los event_ids difieren entre BASE y C2; abortado.",
            file=sys.stderr,
        )
        return 1

    instrumentacion = {
        "BASE": _instrumentacion_de(resumen_base),
        "C2": _instrumentacion_de(resumen_c2),
    }
    instrumentacion_ok = all(
        datos["hay_confirmado"] for datos in instrumentacion.values()
    )

    payload = {
        "metadata": {
            "descripcion": (
                "Replay completo de equivalencia S26/T48 (Oleada 3) sobre la "
                "caché definitiva train con el código instrumentado de la "
                "Oleada 2: BASE desde el snapshot configs/"
                "visor_base_definitivo.json y C2 = mismo snapshot más "
                "overlay_c2. Predicho = ANY frame con top-level "
                "update.fall.event is not None (criterio primario); motor "
                "nuevo por evento, session_id = event_id. mixed excluido "
                "de tp/fp/fn/tn y contado aparte. Si la puerta dura falla, "
                "se escriben los valores reales con gate=false y salida no "
                "cero, sin ajustar nada."
            ),
            "cache_id": CACHE_ID,
            "cache_root": str(CACHE_ROOT),
            "cache_dir": str(CACHE_DIR),
            "split": SPLIT,
            "n_eventos": len(rutas),
            "event_ids": event_ids_base,
            "snapshot": {
                "ruta": "configs/visor_base_definitivo.json",
                "sha256": _sha256_fichero(SNAPSHOT_PATH),
                "bytes": SNAPSHOT_PATH.stat().st_size,
            },
            "overlay_c2": OVERLAY_C2,
            "c2_aplicacion": (
                "dataclasses.replace por sección sobre los settings del "
                "snapshot, con la misma validación de secciones/campos "
                "que configuracion_con_overlay (trazar_cache_tracks.py) "
                "pero SIN leer configs/visor_prueba.json: correcto también "
                "después de que la Oleada 4 adopte C2 en el visor."
            ),
            "base_settings_asdict": asdict(base_settings),
            "c2_settings_asdict": asdict(c2_settings),
            "criterio": (
                "ANY frame con top-level update.fall.event is not None "
                "(primario); sin parada temprana (las trazas "
                "candidate_trace se cuentan en el pase completo)"
            ),
            "esperado": ESPERADO_POR_CONFIG,
            "instrumentacion": {
                "nota": (
                    "Presencia de candidate_trace (conteos no nulos por "
                    "frame/track y trazas confirmado) en el mismo replay; "
                    "NO forma parte de la puerta gate, pero su ausencia "
                    "también produce salida no cero."
                ),
                "por_config": instrumentacion,
                "instrumentacion_ok": instrumentacion_ok,
            },
            "workers": args.workers,
            "entorno": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        },
        "por_config": {"BASE": resumen_base, "C2": resumen_c2},
        "gate": gate,
        "wall_total_s": wall_total,
    }

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    for nombre, resumen in (("BASE", resumen_base), ("C2", resumen_c2)):
        print(
            f"{nombre}: TP{resumen['tp']}/FP{resumen['fp']}/FN{resumen['fn']}"
            f"/TN{resumen['tn']}/mixed{resumen['mixed']} "
            f"P={resumen['precision']:.4f} R={resumen['recall']:.4f} "
            f"F1={resumen['f1']:.4f} F2={resumen['f2']:.4f} "
            f"F3={resumen['f3']:.4f} "
            f"trazas_no_null={resumen['n_traces_no_null']} "
            f"(frame={resumen['n_frame_traces_no_null']}, "
            f"track={resumen['n_track_traces_no_null']}; "
            f"confirmado={resumen['n_confirmado']}) "
            f"wall={resumen['wall_s']:.1f} s"
        )
    print(
        f"gate: base_exacta={gate['base_exacta']} "
        f"c2_exacta={gate['c2_exacta']} supera={gate['supera']} "
        f"instrumentacion_ok={instrumentacion_ok}"
    )
    print(f"Wall total: {wall_total:.1f} s (workers={args.workers})")
    print(f"JSON: {salida}")
    return 0 if gate["supera"] and instrumentacion_ok else 1


if __name__ == "__main__":
    sys.exit(main())
