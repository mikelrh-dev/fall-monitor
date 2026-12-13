"""O4 stages A/B (S25/T41): sensitivity sweep and pairwise interactions.

Replays the definitive train cache (670 events, read-only) through the
real visor shadow-rule engine with a validated per-section overlay on
``configs/visor_prueba.json`` (``motor_con_overlay`` from the O1 glue).
Each config changes exactly one knob versus the visor base; the base
config itself (overlay ``{}``) is evaluated first and must reproduce the
frozen baseline TP341/FP58/FN52/TN201/mixed18 exactly — if it does not,
the sweep aborts with a nonzero exit and writes no outputs.

Predicted fall (primary criterion, calibrar-equivalent): ANY frame of
the event whose top-level ``update.fall.event`` is not None. The replay
stops at the first confirming frame because the criterion is monotone
in the event (once predicted, always predicted); this does not change
any metric.

Labels come from the cache headers (``fall`` / ``not_fallen`` /
``mixed``); ``mixed`` events are counted separately and excluded from
the detector confusion. Configs are replayed in parallel over configs
(``ProcessPoolExecutor``, ``--workers``, default 4); each worker
replays all 670 events sequentially, results are collected in
generation order, and every config is recorded even when its metrics
are identical to the base or the replay errors (errors are recorded,
never hidden).

Run from the repo root with BLAS threads pinned to 1 so the worker
processes do not oversubscribe the CPU (each worker is a full Python
process; numpy/OpenMP thread pools inside them would multiply):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s25_motor/barrido_o4.py --workers 4

Stage A (``--stage sensibilidad``, the default) keeps its original
one-factor-at-a-time generation and outputs. Stage B
(``--stage interacciones``) instead evaluates the base config plus the
18 two-knob overlays listed in ``OVERLAYS_INTERACCIONES`` (motivated by
the Stage A frontier: no single knob reaches FP<=30, and the strongest
single knobs are trunk angle, bbox aspect, keypoint confidence and the
minimum motion window), writing
``salidas/barrido_interacciones_s24.json``/``.csv``. The replay, metrics
and Pareto machinery are shared; the Pareto frontier of a stage is
computed within that stage only.

Stage C (``--stage refinamiento``) evaluates only the NEW candidates of
the trunk x aspect grid plus six extras (22 generated in total) whose
``config_id`` does not already appear in the Stage A/B JSON outputs;
candidates skipped as duplicates are listed in the payload metadata
(``skipped_due_to_duplicate``, with their source stage), and its Pareto
frontier is computed within the Stage C evaluated set. It writes
``salidas/barrido_refinamiento_s24.json``/``.csv`` (metrics only, like
A/B). Note: trunk=35 is the visor base value, so the trunk35 grid rows
carry a distinct ``config_id`` from the Stage A aspect singles while
describing effectively identical settings; they are kept because the
dedupe criterion is ``config_id``, and the metrics equality is checked
again by ``--stage predicciones``.

Stage ``predicciones`` (``--stage predicciones``) replays the UNION of
configurations recorded in the Stage A + B + C JSON outputs (deduped by
``config_id``, first source wins), records the per-event predictions
(primary criterion: any frame with top-level ``fall.event``) for every
configuration, verifies that each recomputed tp/fp/fn/tn equals the
metrics recorded in its source stage (aborting without writing on any
mismatch), and writes ONLY
``salidas/predicciones_por_config_s24.json`` with ``metadata``
(cache id, ordered event ids, per-config source/overlay/metrics, wall
time) and ``predicciones`` (bool per event, in ``event_ids`` order) —
the input O5 grouped validation needs. Stage A/B outputs are never
modified by any stage.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402

from experiments.s25_motor.trazar_cache_tracks import (  # noqa: E402
    configuracion_con_overlay,
    motor_con_overlay,
)

CACHE_DEFINITIVA_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTOS_ESPERADOS = 670
SALIDA_JSON = ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_sensibilidad_s24.json"
SALIDA_CSV = ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_sensibilidad_s24.csv"
SALIDA_JSON_INTERACCIONES = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_interacciones_s24.json"
)
SALIDA_CSV_INTERACCIONES = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_interacciones_s24.csv"
)
SALIDA_JSON_REFINAMIENTO = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_refinamiento_s24.json"
)
SALIDA_CSV_REFINAMIENTO = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "barrido_refinamiento_s24.csv"
)
SALIDA_JSON_PREDICCIONES = (
    ROOT
    / "experiments"
    / "s25_motor"
    / "salidas"
    / "predicciones_por_config_s24.json"
)

BASELINE_ESPERADO = {"tp": 341, "fp": 58, "fn": 52, "tn": 201, "mixed": 18}
PRESUPUESTOS_FP = (30, 45, 60, 75)

# Knob -> swept values, in generation order. The base value of every knob
# is read from the visor config (configuracion_con_overlay({})) at import.
# Inert knobs under multi-track (association_enabled, bootstrap_*) are
# deliberately NOT swept, and no knob outside the visor settings exists.
VALORES_POR_KNOB: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("posture.lying_trunk_min_deg", (25, 30, 40, 45, 50)),
    ("posture.lying_bbox_aspect_min", (0.2, 0.3, 0.5, 0.6, 0.8)),
    ("posture.keypoint_confidence_threshold", (0.05, 0.1, 0.25, 0.35, 0.5)),
    ("tracking.min_iou", (0.1, 0.2, 0.3)),
    ("tracking.max_center_shift", (0.35, 0.75, 1.0)),
    ("tracking.max_gap_ns", (350000000, 1250000000)),
    ("tracking.minimum_body_keypoints", (3, 4)),
    ("tracking.multi_track_min_hits", (1, 3, 4)),
    ("stabilization.confirmation_ns", (62500000, 250000000, 375000000)),
    ("stabilization.max_gap_ns", (350000000, 1250000000)),
    ("fall.lying_confirmation_ns", (31000000, 125000000, 250000000, 500000000)),
    ("fall.candidate_timeout_ns", (1000000000, 2000000000, 6000000000)),
    ("fall.candidate_unknown_tolerance_ns", (0, 1250000000)),
    ("fall.candidate_recovery_tolerance_ns", (0, 300000000)),
    ("fall.pose_gap_tolerance_ns", (0, 1250000000)),
    ("fall.min_motion_window_ns", (100000000, 400000000)),
    ("fall.max_motion_window_ns", (600000000, 2000000000)),
    ("fall.min_descent_ratio", (0.05, 0.1, 0.18, 0.3)),
    ("fall.min_shoulder_speed_ratio_per_s", (0.1, 0.2, 0.5, 0.7)),
    ("fall.min_trunk_rotation_deg", (1, 15, 30)),
    ("fall.min_compression_ratio", (0.1, 0.2, 0.3)),
    ("fall.recumbent_min_descent_ratio", (0.3, 0.6)),
    ("fall.motion_activation_mode", ("paired_vertical",)),
    ("fall.require_posture_cue", (True,)),
    ("fall.recumbent_activation_enabled", (False,)),
)


def _valor_base_knob(knob: str) -> Any:
    seccion, campo = knob.split(".", 1)
    return getattr(getattr(_BASE_SETTINGS, seccion), campo)


_BASE_SETTINGS = configuracion_con_overlay({})

DEFINICIONES_KNOBS: list[dict[str, Any]] = [
    {"knob": knob, "valor_base": _valor_base_knob(knob), "valores": list(valores)}
    for knob, valores in VALORES_POR_KNOB
]


def config_id_para_overlay(overlay: Mapping[str, Any]) -> str:
    """Stable id: SHA-256 of the canonical JSON encoding of the overlay."""
    canonico = json.dumps(
        dict(overlay), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonico.encode("utf-8")).hexdigest()


def generar_configuraciones() -> list[dict[str, Any]]:
    """Base config first, then one single-field overlay per knob value."""
    configuraciones: list[dict[str, Any]] = [
        {
            "orden": 0,
            "config_id": config_id_para_overlay({}),
            "knob": None,
            "valor": None,
            "overlay": {},
        }
    ]
    for knob, valores in VALORES_POR_KNOB:
        seccion, campo = knob.split(".", 1)
        for valor in valores:
            overlay = {seccion: {campo: valor}}
            configuraciones.append(
                {
                    "orden": len(configuraciones),
                    "config_id": config_id_para_overlay(overlay),
                    "knob": knob,
                    "valor": valor,
                    "overlay": overlay,
                }
            )
    return configuraciones


CONFIGURACIONES: list[dict[str, Any]] = generar_configuraciones()

# Stage B (interacciones): the exact pairwise overlays fixed after Stage A,
# in generation order. Each entry changes two knobs (three in the last one)
# versus the visor base; the base config (overlay {}) is prepended by
# generar_configuraciones_interacciones(), for 19 rows in total.
OVERLAYS_INTERACCIONES: tuple[dict[str, Any], ...] = (
    {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.5}},
    {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.6}},
    {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8}},
    {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.5}},
    {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6}},
    {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.8}},
    {
        "posture": {"lying_trunk_min_deg": 25},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {"lying_trunk_min_deg": 30},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {
            "lying_trunk_min_deg": 25,
            "keypoint_confidence_threshold": 0.05,
        }
    },
    {
        "posture": {
            "lying_trunk_min_deg": 30,
            "keypoint_confidence_threshold": 0.05,
        }
    },
    {
        "posture": {"lying_bbox_aspect_min": 0.6},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {"lying_bbox_aspect_min": 0.8},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {
            "lying_bbox_aspect_min": 0.8,
            "keypoint_confidence_threshold": 0.05,
        }
    },
    {
        "posture": {"lying_trunk_min_deg": 25},
        "fall": {"lying_confirmation_ns": 125000000},
    },
    {
        "posture": {"lying_trunk_min_deg": 30},
        "fall": {"lying_confirmation_ns": 125000000},
    },
    {
        "posture": {"lying_trunk_min_deg": 30},
        "fall": {"min_shoulder_speed_ratio_per_s": 0.1},
    },
    {
        "posture": {"lying_trunk_min_deg": 30},
        "fall": {"min_descent_ratio": 0.05},
    },
    {
        "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.6},
        "fall": {"min_motion_window_ns": 100000000},
    },
)


def _config_desde_overlay(orden: int, overlay_especificado: Mapping[str, Any]) -> dict[str, Any]:
    """Config dict for one overlay, with knob/valor describing every field.

    Fields are listed in canonical (sorted section, sorted field) order.
    A single-field overlay keeps the Stage A convention (``knob`` is the
    one ``section.field`` name, ``valor`` the scalar); a multi-field
    overlay joins the names with ``+`` and lists the aligned values (the
    Stage B convention). ``overlay`` itself is authoritative.
    """
    overlay = copy.deepcopy(dict(overlay_especificado))
    campos = [
        (f"{seccion}.{campo}", overlay[seccion][campo])
        for seccion in sorted(overlay)
        for campo in sorted(overlay[seccion])
    ]
    if not campos:
        knob = None
        valor: Any = None
    elif len(campos) == 1:
        knob, valor = campos[0]
    else:
        knob = "+".join(nombre for nombre, _valor in campos)
        valor = [valor_campo for _nombre, valor_campo in campos]
    return {
        "orden": orden,
        "config_id": config_id_para_overlay(overlay),
        "knob": knob,
        "valor": valor,
        "overlay": overlay,
    }


def generar_configuraciones_interacciones() -> list[dict[str, Any]]:
    """Stage B: base config first, then the 18 pairwise overlays above."""
    configuraciones: list[dict[str, Any]] = [_config_desde_overlay(0, {})]
    for overlay_especificado in OVERLAYS_INTERACCIONES:
        configuraciones.append(
            _config_desde_overlay(len(configuraciones), overlay_especificado)
        )
    return configuraciones


# Stage C (refinamiento): candidate overlays fixed after Stage B, in
# generation order. The grid crosses lying_trunk_min_deg in
# (20, 25, 30, 35) with lying_bbox_aspect_min in (0.5, 0.6, 0.7, 0.8)
# (16 combos; the trunk25/30 x aspect combos with aspect in
# (0.5, 0.6, 0.8) already exist in Stage B and are skipped by
# config_id, while the trunk35 rows do NOT collide by config_id with
# the Stage A aspect singles even though 35 is the base trunk value),
# followed by the six extras below (the trunk20 single is not in the
# grid because the grid requires aspect >= 0.5). 22 candidates total.
OVERLAYS_EXTRAS_REFINAMIENTO: tuple[dict[str, Any], ...] = (
    {
        "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.8},
        "fall": {"min_motion_window_ns": 100000000},
    },
    {
        "posture": {
            "lying_trunk_min_deg": 25,
            "lying_bbox_aspect_min": 0.8,
            "keypoint_confidence_threshold": 0.05,
        }
    },
    {
        "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
        "fall": {"lying_confirmation_ns": 125000000},
    },
    {"posture": {"lying_trunk_min_deg": 20}},
)

OVERLAYS_REFINAMIENTO_CANDIDATOS: tuple[dict[str, Any], ...] = tuple(
    [
        {
            "posture": {
                "lying_trunk_min_deg": trunk,
                "lying_bbox_aspect_min": aspecto,
            }
        }
        for trunk in (20, 25, 30, 35)
        for aspecto in (0.5, 0.6, 0.7, 0.8)
    ]
    + list(OVERLAYS_EXTRAS_REFINAMIENTO)
)


def generar_candidatos_refinamiento() -> list[dict[str, Any]]:
    """The 22 Stage C candidate configs (no base), ``orden`` = generation order."""
    return [
        _config_desde_overlay(orden, overlay)
        for orden, overlay in enumerate(OVERLAYS_REFINAMIENTO_CANDIDATOS)
    ]


def filtrar_candidatos_refinamiento(
    candidatas: Sequence[Mapping[str, Any]],
    ids_existentes_por_fuente: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split candidates into (evaluables, omitidas) by existing config_id.

    ``ids_existentes_por_fuente`` maps a source-stage label to the
    config_ids already recorded for that stage (Stage A/B JSON outputs).
    An omitted candidate records its source stage(s): ``fuente_stage``
    is the first source (in mapping order) that already has its
    config_id and ``fuentes_stage`` lists all of them, plus its
    ``orden_candidato`` in the generated candidate list. Evaluables are
    renumbered ``orden`` 0..n-1 in candidate generation order.
    """
    indice: dict[str, list[str]] = {}
    for fuente, ids in (ids_existentes_por_fuente or {}).items():
        for config_id in ids:
            indice.setdefault(str(config_id), []).append(str(fuente))

    evaluables: list[dict[str, Any]] = []
    omitidas: list[dict[str, Any]] = []
    for candidata in candidatas:
        fuentes = indice.get(candidata["config_id"])
        if fuentes:
            omitidas.append(
                {
                    "config_id": candidata["config_id"],
                    "overlay": copy.deepcopy(dict(candidata["overlay"])),
                    "fuente_stage": fuentes[0],
                    "fuentes_stage": list(fuentes),
                    "orden_candidato": candidata["orden"],
                }
            )
        else:
            nueva = copy.deepcopy(dict(candidata))
            nueva["orden"] = len(evaluables)
            evaluables.append(nueva)
    return evaluables, omitidas


def generar_configuraciones_refinamiento(
    ids_existentes_por_fuente: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage C: (evaluables, omitidas) after dedupe by config_id.

    With no existing ids every candidate is evaluable; ``main`` passes
    the ids recorded in the Stage A/B JSON outputs, so only genuinely
    new configurations are evaluated (and recorded).
    """
    return filtrar_candidatos_refinamiento(
        generar_candidatos_refinamiento(), ids_existentes_por_fuente
    )


def generar_configuraciones_por_etapa(
    etapa: str,
    ids_existentes_por_fuente: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluable configurations for ``sensibilidad``|``interacciones``|``refinamiento``."""
    if etapa == "sensibilidad":
        return generar_configuraciones()
    if etapa == "interacciones":
        return generar_configuraciones_interacciones()
    if etapa == "refinamiento":
        evaluables, _omitidas = generar_configuraciones_refinamiento(
            ids_existentes_por_fuente
        )
        return evaluables
    raise ValueError(f"etapa desconocida: {etapa!r}")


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


def _resumen_pareto(
    fila: Mapping[str, Any], incluir_overlay: bool = False
) -> dict[str, Any]:
    metricas = fila["metricas"]
    resumen = {
        "config_id": fila["config_id"],
        "fp": metricas["fp"],
        "tp": metricas["tp"],
        "fn": metricas["fn"],
        "precision": metricas.get("precision"),
        "recall": metricas["recall"],
        "specificity": metricas.get("specificity"),
        "f1": metricas.get("f1"),
        "f2": metricas.get("f2"),
        "f3": metricas.get("f3"),
    }
    if incluir_overlay and fila.get("overlay") is not None:
        resumen["overlay"] = fila["overlay"]
    if fila.get("knob") is not None:
        resumen["knob"] = fila["knob"]
        resumen["valor"] = fila["valor"]
    return resumen


def calcular_pareto(
    resultados: Sequence[Mapping[str, Any]],
    presupuestos: Sequence[int] = PRESUPUESTOS_FP,
    incluir_overlay: bool = False,
) -> dict[str, Any]:
    """Non-dominated frontier (max recall per FP level) + best per FP budget.

    Dominance: lower FP and higher-or-equal recall wins; ties break by
    lower FP, then config_id. Errored rows (no metricas) are excluded.
    """
    validas = [r for r in resultados if r.get("metricas")]

    mejor_por_fp: dict[int, Mapping[str, Any]] = {}
    for fila in validas:
        fp = fila["metricas"]["fp"]
        actual = mejor_por_fp.get(fp)
        if actual is None or (-fila["metricas"]["recall"], fila["config_id"]) < (
            -actual["metricas"]["recall"],
            actual["config_id"],
        ):
            mejor_por_fp[fp] = fila

    frontera: list[dict[str, Any]] = []
    mejor_recall_previo = -1.0
    for fp in sorted(mejor_por_fp):
        fila = mejor_por_fp[fp]
        if fila["metricas"]["recall"] > mejor_recall_previo:
            frontera.append(_resumen_pareto(fila, incluir_overlay))
            mejor_recall_previo = fila["metricas"]["recall"]

    por_presupuesto: dict[int, Any] = {}
    for presupuesto in presupuestos:
        candidatas = [
            r for r in validas if r["metricas"]["fp"] <= presupuesto
        ]
        if not candidatas:
            por_presupuesto[presupuesto] = None
            continue
        mejor = min(
            candidatas,
            key=lambda r: (
                -r["metricas"]["recall"],
                r["metricas"]["fp"],
                r["config_id"],
            ),
        )
        por_presupuesto[presupuesto] = _resumen_pareto(mejor, incluir_overlay)

    return {"frontera": frontera, "por_presupuesto": por_presupuesto}


# --------------------------------------------------------------------------
# Per-event predictions backfill (--stage predicciones)
# --------------------------------------------------------------------------

CLAVES_METRICAS_COMPARACION = ("tp", "fp", "fn", "tn")


def _cargar_payload_etapa(ruta: Path) -> dict[str, Any]:
    payload = json.loads(ruta.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(
        payload.get("resultados"), list
    ):
        raise ValueError(f"{ruta}: payload sin lista 'resultados'")
    return payload


def _ids_por_fuente_desde_payloads(
    payloads: Sequence[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """{stage label (payload ``stage``): [config_id, ...]} in file order."""
    resultado: dict[str, list[str]] = {}
    for payload in payloads:
        etiqueta = str(payload.get("stage") or "desconocida")
        resultado[etiqueta] = [
            str(fila["config_id"]) for fila in payload["resultados"]
        ]
    return resultado


def construir_union_configuraciones(
    fuentes: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Union of the configurations recorded in the Stage A/B/C payloads.

    Deduped by ``config_id`` (first source wins, sources in the given
    order); ``fuente_por_config`` keeps, per config_id, the source
    ``stage`` label, the recorded ``overlay`` and the recorded
    ``metricas`` for the later equality assertion. Raises ValueError
    if a recorded config_id does not match its recorded overlay.
    """
    configuraciones: list[dict[str, Any]] = []
    fuente_por_config: dict[str, dict[str, Any]] = {}
    for payload in fuentes:
        stage = str(payload.get("stage") or "")
        for fila in payload["resultados"]:
            config_id = str(fila["config_id"])
            if config_id in fuente_por_config:
                continue
            overlay = copy.deepcopy(dict(fila["overlay"]))
            if config_id_para_overlay(overlay) != config_id:
                raise ValueError(
                    f"config_id {config_id} no coincide con su overlay "
                    f"registrado en la etapa {stage!r}: {overlay!r}"
                )
            configuraciones.append(
                {
                    "orden": len(configuraciones),
                    "config_id": config_id,
                    "knob": fila.get("knob"),
                    "valor": copy.deepcopy(fila.get("valor")),
                    "overlay": overlay,
                }
            )
            metricas = fila.get("metricas")
            fuente_por_config[config_id] = {
                "stage": stage,
                "overlay": copy.deepcopy(overlay),
                "metricas": copy.deepcopy(dict(metricas))
                if metricas is not None
                else None,
            }
    return configuraciones, fuente_por_config


def verificar_metricas_registradas(
    fuente_por_config: Mapping[str, Mapping[str, Any]],
    metricas_recomputadas: Mapping[str, Mapping[str, Any] | None],
) -> None:
    """Fail loudly (ValueError listing every mismatch) unless each
    recomputed tp/fp/fn/tn equals the metrics recorded in its source
    stage. A config without recomputation or without recorded metrics
    is also a mismatch."""
    diferencias: list[str] = []
    for config_id, fuente in fuente_por_config.items():
        registradas = fuente.get("metricas")
        recomputadas = metricas_recomputadas.get(config_id)
        if registradas is None:
            diferencias.append(f"{config_id}: sin metricas registradas")
            continue
        if recomputadas is None:
            diferencias.append(f"{config_id}: sin metricas recomputadas")
            continue
        for clave in CLAVES_METRICAS_COMPARACION:
            if registradas.get(clave) != recomputadas.get(clave):
                diferencias.append(
                    f"{config_id} {clave}: registrado="
                    f"{registradas.get(clave)} recomputado="
                    f"{recomputadas.get(clave)}"
                )
    if diferencias:
        raise ValueError(
            "Las metricas recomputadas no coinciden con las registradas:\n"
            + "\n".join(diferencias)
        )


def predicciones_en_orden(
    predicciones_por_evento: Mapping[str, Any], event_ids: Sequence[str]
) -> list[bool]:
    """Prediction list aligned with ``event_ids``; KeyError if any event is missing."""
    return [bool(predicciones_por_evento[event_id]) for event_id in event_ids]


# --------------------------------------------------------------------------
# Per-config replay (worker side; top-level so it pickles under spawn)
# --------------------------------------------------------------------------

_RUTAS_EVENTOS: list[Path] = []


def _inicializar_worker(rutas: Sequence[Path]) -> None:
    global _RUTAS_EVENTOS
    _RUTAS_EVENTOS = [Path(r) for r in rutas]


def _predecir_evento(motor: Any, event_id: str, frames: Sequence[Mapping[str, Any]]) -> bool:
    """Primary criterion for one event: ANY frame with ``fall.event`` set.

    Stops at the first confirming frame (the criterion is monotone in
    the event, so this changes no metric).
    """
    for frame in frames:
        detecciones = tuple(
            _detection_from_record(record)
            for record in (frame.get("detections") or [])
        )
        update = motor.update(
            detecciones,
            event_ns=frame["timestamp_ns"],
            session_id=event_id,
        )
        if update.fall.event is not None:
            return True
    return False


def _evaluar_configuracion(config: Mapping[str, Any]) -> dict[str, Any]:
    inicio = time.perf_counter()
    resultado: dict[str, Any] = {
        "orden": config["orden"],
        "config_id": config["config_id"],
        "knob": config["knob"],
        "valor": config["valor"],
        "overlay": dict(config["overlay"]),
        "metricas": None,
        "por_dataset": None,
        "duracion_s": None,
        "error": None,
        # Internal (stripped before writing sweep outputs; consumed by
        # --stage predicciones): ordered event ids and the per-event
        # prediction under the primary criterion.
        "event_ids": [],
        "predicciones_evento": {},
    }
    try:
        overlay = config["overlay"]
        etiquetas: list[str] = []
        predicciones: list[bool] = []
        por_dataset: dict[str, tuple[list[str], list[bool]]] = {}
        for ruta in _RUTAS_EVENTOS:
            header, frames = _read_event_cache(
                ruta, cache_id=CACHE_DEFINITIVA_ID, split=SPLIT
            )
            etiqueta = str(header.get("label") or "")
            dataset = str(header.get("dataset") or "unknown")
            event_id = str(header["event_id"])
            motor = motor_con_overlay(overlay)
            predicho = _predecir_evento(motor, event_id, frames)
            etiquetas.append(etiqueta)
            predicciones.append(predicho)
            resultado["event_ids"].append(event_id)
            resultado["predicciones_evento"][event_id] = predicho
            par = por_dataset.setdefault(dataset, ([], []))
            par[0].append(etiqueta)
            par[1].append(predicho)
        resultado["metricas"] = calcular_metricas(etiquetas, predicciones)
        resultado["por_dataset"] = {
            dataset: calcular_metricas(ets, preds)
            for dataset, (ets, preds) in sorted(por_dataset.items())
        }
    except Exception as exc:  # recorded, never hidden
        resultado["error"] = f"{type(exc).__name__}: {exc}"
    resultado["duracion_s"] = time.perf_counter() - inicio
    return resultado


def _coincide_baseline(metricas: Mapping[str, Any] | None) -> bool:
    return metricas is not None and all(
        metricas.get(clave) == valor for clave, valor in BASELINE_ESPERADO.items()
    )


def _escribir_csv(ruta: Path, resultados: Sequence[Mapping[str, Any]]) -> None:
    columnas = [
        "orden",
        "config_id",
        "knob",
        "valor",
        "overlay",
        "tp",
        "fp",
        "fn",
        "tn",
        "mixed",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "f3",
        "duracion_s",
        "error",
    ]
    with ruta.open("w", newline="", encoding="utf-8") as fichero:
        writer = csv.DictWriter(fichero, fieldnames=columnas)
        writer.writeheader()
        for resultado in resultados:
            metricas = resultado.get("metricas") or {}
            fila = {
                "orden": resultado["orden"],
                "config_id": resultado["config_id"],
                "knob": resultado["knob"] or "",
                "valor": ""
                if resultado["valor"] is None
                else json.dumps(resultado["valor"], ensure_ascii=False),
                "overlay": json.dumps(
                    resultado["overlay"], sort_keys=True, ensure_ascii=False
                ),
                "duracion_s": resultado["duracion_s"],
                "error": resultado["error"] or "",
            }
            for clave in (
                "tp",
                "fp",
                "fn",
                "tn",
                "mixed",
                "precision",
                "recall",
                "specificity",
                "f1",
                "f2",
                "f3",
            ):
                fila[clave] = metricas.get(clave, "")
            writer.writerow(fila)


_CAMPOS_INTERNOS_RESULTADO = ("event_ids", "predicciones_evento")


def _resultados_publicos(
    resultados: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Sweep-output rows: worker results without the internal per-event fields."""
    return [
        {
            clave: valor
            for clave, valor in resultado.items()
            if clave not in _CAMPOS_INTERNOS_RESULTADO
        }
        for resultado in resultados
    ]


def _ejecutar_predicciones(rutas: Sequence[Path], workers: int) -> int:
    """``--stage predicciones``: replay the A+B+C union and record one
    bool per event/config, asserting recorded-metrics equality first."""
    rutas_fuente = (
        SALIDA_JSON,
        SALIDA_JSON_INTERACCIONES,
        SALIDA_JSON_REFINAMIENTO,
    )
    try:
        payloads = [_cargar_payload_etapa(ruta) for ruta in rutas_fuente]
        configuraciones, fuente_por_config = construir_union_configuraciones(
            payloads
        )
    except (OSError, ValueError, KeyError) as exc:
        print(
            f"ERROR: no se pudo construir la union A+B+C de configuraciones: "
            f"{type(exc).__name__}: {exc}. Predicciones abortado sin "
            f"escribir salidas.",
            file=sys.stderr,
        )
        return 1

    inicio_total = time.perf_counter()
    pool = ProcessPoolExecutor(
        max_workers=workers,
        initializer=_inicializar_worker,
        initargs=(list(rutas),),
    )
    try:
        futuros = [
            pool.submit(_evaluar_configuracion, config)
            for config in configuraciones
        ]
        resultados = [futuro.result() for futuro in futuros]
    finally:
        pool.shutdown(wait=True)
    duracion_total = time.perf_counter() - inicio_total

    errores = [r for r in resultados if r["error"] is not None]
    if errores:
        for resultado in errores:
            print(
                f"ERROR: replay fallido en {resultado['config_id']}: "
                f"{resultado['error']}",
                file=sys.stderr,
            )
        print(
            "Predicciones abortado sin escribir salidas.",
            file=sys.stderr,
        )
        return 1

    event_ids = list(resultados[0]["event_ids"]) if resultados else []
    for resultado in resultados:
        if list(resultado["event_ids"]) != event_ids:
            print(
                "ERROR: los event_ids difieren entre configuraciones; "
                "predicciones abortado sin escribir salidas.",
                file=sys.stderr,
            )
            return 1

    por_id = {r["config_id"]: r for r in resultados}
    base = por_id.get(config_id_para_overlay({}))
    if base is None or not _coincide_baseline(base.get("metricas")):
        print(
            "ERROR: la configuracion base recomputada no reproduce el "
            f"baseline esperado {BASELINE_ESPERADO}; observado "
            f"{None if base is None else base.get('metricas')}. "
            "Predicciones abortado sin escribir salidas.",
            file=sys.stderr,
        )
        return 1

    try:
        verificar_metricas_registradas(
            fuente_por_config,
            {cid: r.get("metricas") for cid, r in por_id.items()},
        )
        predicciones = {
            config["config_id"]: predicciones_en_orden(
                por_id[config["config_id"]]["predicciones_evento"], event_ids
            )
            for config in configuraciones
        }
    except (ValueError, KeyError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        print(
            "Predicciones abortado sin escribir salidas.",
            file=sys.stderr,
        )
        return 1

    payload = {
        "metadata": {
            "descripcion": (
                "Predicciones por evento (criterio primario: ANY frame "
                "con update.fall.event is not None) para la union de "
                "configuraciones de las etapas A (sensibilidad), B "
                "(interacciones) y C (refinamiento), recalculadas por "
                "replay sobre la cache definitiva train y verificadas "
                "contra las metricas registradas en cada etapa fuente "
                "(tp/fp/fn/tn). Entrada para la validacion agrupada O5."
            ),
            "cache_id": CACHE_DEFINITIVA_ID,
            "cache_root": str(CACHE_ROOT),
            "split": SPLIT,
            "n_eventos": len(rutas),
            "event_ids": event_ids,
            "n_configuraciones": len(configuraciones),
            "fuente_por_config": fuente_por_config,
            "verificacion_metricas_registradas": True,
            "duracion_total_s": duracion_total,
            "workers": workers,
            "entorno": {
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        },
        "predicciones": predicciones,
    }
    SALIDA_JSON_PREDICCIONES.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_JSON_PREDICCIONES.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(
        f"Predicciones registradas: {len(configuraciones)} configuraciones "
        f"x {len(event_ids)} eventos"
    )
    print(
        "Verificacion de metricas OK: tp/fp/fn/tn recomputados == "
        "registrados en A/B/C para todas las configuraciones"
    )
    print(f"Duración total: {duracion_total:.1f} s (workers={workers})")
    print(f"JSON: {SALIDA_JSON_PREDICCIONES}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "O4 (S25/T41): barrido con overlay sobre el visor en la caché "
            "definitiva train. Etapa A (--stage sensibilidad, defecto): "
            "un factor a la vez. Etapa B (--stage interacciones): las 18 "
            "interacciones por pares de OVERLAYS_INTERACCIONES más la base. "
            "Etapa C (--stage refinamiento): solo las candidatas nuevas "
            "del grid tronco x aspecto más 6 extras (sin duplicados de "
            "A/B por config_id). --stage predicciones: predicciones por "
            "evento de la union A+B+C verificadas contra las metricas "
            "registradas. "
            "Ejecutar con OMP_NUM_THREADS=1 y MKL_NUM_THREADS=1 para no "
            "sobre-suscribir la CPU entre workers."
        )
    )
    parser.add_argument(
        "--stage",
        choices=(
            "sensibilidad",
            "interacciones",
            "refinamiento",
            "predicciones",
        ),
        default="sensibilidad",
        help=(
            "etapa del barrido (defecto: sensibilidad, comportamiento y "
            "salidas de la etapa A sin cambios)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="procesos en paralelo sobre configuraciones (defecto: 4)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers debe ser >= 1")

    cache_dir = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {cache_dir} "
            f"y hay {len(rutas)}; barrido abortado.",
            file=sys.stderr,
        )
        return 1

    if args.stage == "predicciones":
        return _ejecutar_predicciones(rutas, args.workers)

    omitidas_refinamiento: list[dict[str, Any]] = []
    if args.stage == "interacciones":
        configuraciones = generar_configuraciones_interacciones()
        salida_json = SALIDA_JSON_INTERACCIONES
        salida_csv = SALIDA_CSV_INTERACCIONES
        etapa_payload = "O4_stage_B_interacciones"
        descripcion = (
            "Barrido de interacciones por pares (S25/T41, etapa B) sobre "
            "la caché definitiva train con overlay sobre el visor: base "
            "más los 18 overlays de definiciones_interacciones. Predicho "
            "= ANY frame con update.fall.event is not None (primario). "
            "mixed excluido de la confusión del detector. La frontera de "
            "Pareto se calcula solo dentro de esta etapa."
        )
        definiciones = copy.deepcopy(list(OVERLAYS_INTERACCIONES))
        metadatos_extra = {
            "stage_cli": args.stage,
            "definiciones_interacciones": definiciones,
        }
    elif args.stage == "refinamiento":
        try:
            payloads_previos = [
                _cargar_payload_etapa(ruta)
                for ruta in (SALIDA_JSON, SALIDA_JSON_INTERACCIONES)
            ]
        except (OSError, ValueError, KeyError) as exc:
            print(
                "ERROR: no se pudieron leer las salidas de las etapas "
                f"A/B para deduplicar la etapa C: {type(exc).__name__}: "
                f"{exc}. Barrido abortado sin escribir salidas.",
                file=sys.stderr,
            )
            return 1
        ids_por_fuente = _ids_por_fuente_desde_payloads(payloads_previos)
        configuraciones, omitidas_refinamiento = (
            generar_configuraciones_refinamiento(ids_por_fuente)
        )
        salida_json = SALIDA_JSON_REFINAMIENTO
        salida_csv = SALIDA_CSV_REFINAMIENTO
        etapa_payload = "O4_stage_C_refinamiento"
        descripcion = (
            "Barrido de refinamiento (S25/T41, etapa C) sobre la caché "
            "definitiva train con overlay sobre el visor: solo las "
            "configuraciones nuevas del grid tronco x aspecto "
            "(22 candidatas generadas) más 6 extras, omitiendo por "
            "config_id las ya registradas en las etapas A/B (ver "
            "skipped_due_to_duplicate). Sin configuración base: ya "
            "evaluada en A/B; su reproducción se verifica en "
            "--stage predicciones. Predicho = ANY frame con "
            "update.fall.event is not None (primario). mixed excluido "
            "de la confusión del detector. La frontera de Pareto se "
            "calcula solo dentro de esta etapa."
        )
        definiciones = copy.deepcopy(list(OVERLAYS_REFINAMIENTO_CANDIDATOS))
        metadatos_extra = {
            "stage_cli": args.stage,
            "definiciones_refinamiento": definiciones,
            "candidatos_generados": len(OVERLAYS_REFINAMIENTO_CANDIDATOS),
            "skipped_due_to_duplicate": omitidas_refinamiento,
            "n_skipped_due_to_duplicate": len(omitidas_refinamiento),
            "skipped_por_fuente": {
                fuente: sum(
                    1
                    for o in omitidas_refinamiento
                    if o["fuente_stage"] == fuente
                )
                for fuente in ids_por_fuente
            },
        }
    else:
        configuraciones = CONFIGURACIONES
        salida_json = SALIDA_JSON
        salida_csv = SALIDA_CSV
        etapa_payload = "O4_stage_A_sensibilidad"
        descripcion = (
            "Barrido un-factor-a-la-vez (S25/T41, etapa A) sobre la caché "
            "definitiva train con overlay sobre el visor. Predicho = ANY "
            "frame con update.fall.event is not None (primario). "
            "mixed excluido de la confusión del detector."
        )
        definiciones = DEFINICIONES_KNOBS
        metadatos_extra = {}

    # Baseline gate only where the base config is evaluated (A/B): the
    # base (orden 0) is collected first; if it does not reproduce the
    # frozen baseline, abort without writing outputs. Stage C has no
    # base row (already evaluated in A/B and skipped as duplicate);
    # its metrics are verified by --stage predicciones instead.
    con_gate_base = args.stage in ("sensibilidad", "interacciones")
    inicio_total = time.perf_counter()
    resultados_internos: list[dict[str, Any]] = []
    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_inicializar_worker,
        initargs=(rutas,),
    )
    try:
        futuros = [
            pool.submit(_evaluar_configuracion, config)
            for config in configuraciones
        ]
        if con_gate_base:
            resultado_base = futuros[0].result()
            if not _coincide_baseline(resultado_base.get("metricas")):
                for futuro in futuros[1:]:
                    futuro.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                print(
                    "ERROR: la configuración base no reproduce el baseline "
                    f"esperado {BASELINE_ESPERADO}; observado "
                    f"{resultado_base.get('metricas')} "
                    f"(error={resultado_base.get('error')}). "
                    "Barrido abortado sin escribir salidas.",
                    file=sys.stderr,
                )
                return 1
            resultados_internos = [resultado_base] + [
                f.result() for f in futuros[1:]
            ]
        else:
            resultados_internos = [f.result() for f in futuros]
    finally:
        pool.shutdown(wait=True)
    duracion_total = time.perf_counter() - inicio_total
    resultados = _resultados_publicos(resultados_internos)

    pareto = calcular_pareto(
        resultados,
        PRESUPUESTOS_FP,
        incluir_overlay=(args.stage != "sensibilidad"),
    )
    n_errores = sum(1 for r in resultados if r["error"] is not None)
    payload = {
        "stage": etapa_payload,
        **metadatos_extra,
        "descripcion": descripcion,
        "cache_id": CACHE_DEFINITIVA_ID,
        "cache_root": str(CACHE_ROOT),
        "split": SPLIT,
        "n_eventos": len(rutas),
        "baseline_esperado": dict(BASELINE_ESPERADO),
        "baseline_check": con_gate_base,
        "metricas_base": resultados[0]["metricas"] if con_gate_base else None,
        "definiciones_knobs": definiciones,
        "presupuestos_fp": list(PRESUPUESTOS_FP),
        "pareto": {
            "frontera": pareto["frontera"],
            "por_presupuesto": {
                str(presupuesto): valor
                for presupuesto, valor in pareto["por_presupuesto"].items()
            },
        },
        "n_configuraciones": len(resultados),
        "n_errores": n_errores,
        "resultados": resultados,
        "duracion_total_s": duracion_total,
        "workers": args.workers,
        "entorno": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    salida_json.parent.mkdir(parents=True, exist_ok=True)
    salida_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _escribir_csv(salida_csv, resultados)

    if con_gate_base:
        base = resultados[0]["metricas"]
        print(
            f"Baseline OK: TP{base['tp']}/FP{base['fp']}/FN{base['fn']}"
            f"/TN{base['tn']}/mixed{base['mixed']}"
        )
    else:
        print(
            "Etapa C (refinamiento): sin fila base (omitida por "
            "duplicado con A/B); baseline verificada en las etapas A/B "
            "y de nuevo en --stage predicciones."
        )
    print(f"Configuraciones evaluadas: {len(resultados)} (errores: {n_errores})")
    print(f"Duración total: {duracion_total:.1f} s (workers={args.workers})")
    print(f"JSON: {salida_json}")
    print(f"CSV: {salida_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
