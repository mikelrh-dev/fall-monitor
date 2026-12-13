"""O6 (S25/T43): permanence non-regression guard + isolated bilateral grid.

Experiment-side only. Replays the definitive train cache (read-only)
through the real visor shadow engine via ``motor_con_overlay`` (O1 glue,
overlay over ``configs/visor_prueba.json``), once per event per detector
config, and feeds each frame's ``update.tracks`` to a fresh permanence
manager per event. The permanence manager/evaluator are imported read-only
from ``experiments.permanencia.calibrar_permanencia``
(``_EvaluadorBilateral``, ``_PermanenciaVariante``, ``_criterios``,
``PERSISTENCIA_S``) — no bilateral logic is copied here and ``src/`` is
untouched. Crediting semantics are exactly the existing
``PermanenciaMultiTrack``/``FloorTimer`` with ``tolerar_huecos=True``,
``persistence_s=3.0``, ``rearm_s=2.0``, ``max_gap_s=0.5`` as wired by the
calibration module: brief absences keep the episode but credit no time.

Guard (predeclared): on the FIXED evaluable set (217 event_ids from the
provisional informe ``experiments/permanencia/salidas/calibracion_train.json``
events of ``bilateral_sombra_35_0.4``: label ``fall`` + ``predicho_sombra``
+ ``span_lying_sombra_max_s >= 3.0``), a candidate passes iff its bilateral
permanence alerts on that same fixed set are ``>= 192`` (= definitive
baseline 194 − 2). Both deltas (vs 194 definitive, primary; vs 193
provisional reference) are always reported.

Isolated bilateral variants: under the BASE detector (``{}``) only, a
9-variant grid trunk {30,35,40} x aspect {0.4,0.6,0.8} (subclasses of the
calibration bilateral evaluator; criteria ``_criterios(60.0, 1.1)``
unchanged otherwise) is fed from the SAME single baseline motor replay.

Baseline sanity (abort without writing if unmet): BASE detector must
reproduce TP341/FP58/FN52/TN201 and the fixed-set bilateral alerts must
reproduce 194.

Run from the repo root (CPU only)::

    $env:PYTHONPATH='src;scripts'; $env:CUDA_VISIBLE_DEVICES=''
    $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s25_motor/permanencia_o6.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402

from experiments.permanencia.calibrar_permanencia import (  # noqa: E402
    PERSISTENCIA_S,
    _EvaluadorBilateral,
    _PermanenciaVariante,
    _criterios,
)
from experiments.s25_motor.trazar_cache_tracks import motor_con_overlay  # noqa: E402

CACHE_DEFINITIVA_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
INFORME_PROVISIONAL = (
    ROOT / "experiments" / "permanencia" / "salidas" / "calibracion_train.json"
)
VARIANTE_PROVISIONAL = "bilateral_sombra_35_0.4"
SALIDA_JSON = ROOT / "experiments" / "s25_motor" / "salidas" / "o6_permanencia_s24.json"

BASELINE_DEFINITIVA_FIJO = 194
REFERENCIA_PROVISIONAL = 193
UMBRAL_GUARDA = BASELINE_DEFINITIVA_FIJO - 2  # 192 (primary interpretation)
DETECTOR_ESPERADO_BASE = {"tp": 341, "fp": 58, "fn": 52, "tn": 201}
FIJO_ESPERADO_N = 217
FIJO_ESPERADO_ALERTAS_BASE = 194

# Predeclared detector configs (overlay over visor base via motor_con_overlay).
CONFIGURACIONES_DETECTOR: list[dict[str, Any]] = [
    {"nombre": "BASE", "descripcion": "control (visor base, overlay vacio)",
     "overlay": {}},
    {"nombre": "C1", "descripcion": "fold F0/F3 selection",
     "overlay": {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.8}}},
    {"nombre": "C2", "descripcion": "fold F1",
     "overlay": {
         "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
         "fall": {"min_motion_window_ns": 100000000},
     }},
    {"nombre": "C3", "descripcion": "fold F2",
     "overlay": {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.6}}},
    {"nombre": "C4", "descripcion": "fold F4 + in-sample best",
     "overlay": {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.7}}},
]


def extraer_conjunto_fijo(eventos: Sequence[Mapping[str, Any]]) -> list[str]:
    """Sorted fixed evaluable IDs: fall + predicho_sombra + span >= 3.0 s."""
    return sorted(
        str(e["event_id"])
        for e in eventos
        if e.get("label") == "fall"
        and e.get("predicho_sombra")
        and float(e.get("span_lying_sombra_max_s", 0.0)) >= PERSISTENCIA_S
    )


def veredicto_guarda(alertas_fijas: int) -> dict[str, Any]:
    """Non-regression guard verdict. Primary rule: alerts >= 192 (=194-2)."""
    return {
        "alertas_conjunto_fijo": int(alertas_fijas),
        "baseline_definitiva": BASELINE_DEFINITIVA_FIJO,
        "referencia_provisional": REFERENCIA_PROVISIONAL,
        "umbral_guarda": UMBRAL_GUARDA,
        "pasa_guarda": int(alertas_fijas) >= UMBRAL_GUARDA,
        "delta_vs_194": int(alertas_fijas) - BASELINE_DEFINITIVA_FIJO,
        "delta_vs_193": int(alertas_fijas) - REFERENCIA_PROVISIONAL,
        "interpretacion": (
            "Guard pass = fixed-set alerts >= 192 (= definitive baseline 194 - 2; "
            "primary). The provisional-reference reading would be >= 191 "
            "(= 193 - 2); both deltas are reported and the verdict key "
            "`pasa_guarda` uses >= 192."
        ),
    }


def superficie_desde_evento(event_id: str, dataset: str = "unknown") -> str:
    """FallVision surface token from event_id; anything else falls back to dataset.

    ``nf_raw_b`` -> cama, ``nf_raw_c`` -> silla, ``nf_raw_s`` -> de_pie.
    Events without an ``nf_raw_<b|c|s>`` token are keyed by their dataset.
    """
    if "nf_raw_b" in event_id:
        return "cama"
    if "nf_raw_c" in event_id:
        return "silla"
    if "nf_raw_s" in event_id:
        return "de_pie"
    return dataset


def generar_variantes_bilaterales() -> list[dict[str, Any]]:
    """9 isolated bilateral variants: trunk {30,35,40} x aspect {0.4,0.6,0.8}.

    Each variant subclasses the calibration ``_EvaluadorBilateral`` with
    class attributes ``umbral_tronco_deg``/``aspecto_minimo``; criteria are
    ``_criterios(60.0, 1.1)`` unchanged otherwise. The current (35.0, 0.4)
    combination is included.
    """
    variantes = []
    for trunk_deg in (30.0, 35.0, 40.0):
        for aspect_min in (0.4, 0.6, 0.8):
            clase = type(
                f"_EvaluadorBilateral_{int(trunk_deg)}_{str(aspect_min).replace('.', 'p')}",
                (_EvaluadorBilateral,),
                {
                    "umbral_tronco_deg": float(trunk_deg),
                    "aspecto_minimo": float(aspect_min),
                },
            )
            variantes.append(
                {
                    "nombre": f"bilateral_{int(trunk_deg)}_{aspect_min:g}",
                    "trunk_deg": float(trunk_deg),
                    "aspect_min": float(aspect_min),
                    "clase_evaluador": clase,
                    "criterios": _criterios(60.0, 1.1),
                }
            )
    return variantes


def resumir_eventos(
    eventos: Sequence[Mapping[str, Any]], conjunto_fijo: set[str] | frozenset[str]
) -> dict[str, Any]:
    """Summarise per-event rows for one permanence manager / detector config."""
    fijo = set(conjunto_fijo)
    detector = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0}
    for e in eventos:
        label = e.get("label", "")
        pred = bool(e.get("predicho_sombra"))
        if label == "mixed":
            detector["mixed"] += 1
        elif label == "fall" and pred:
            detector["tp"] += 1
        elif label == "fall":
            detector["fn"] += 1
        elif label == "not_fallen" and pred:
            detector["fp"] += 1
        elif label == "not_fallen":
            detector["tn"] += 1

    eventos_fijo = [e for e in eventos if str(e["event_id"]) in fijo]
    alertantes_fijo = [e for e in eventos_fijo if e.get("alerta_permanencia")]
    propios = [
        e
        for e in eventos
        if e.get("label") == "fall"
        and e.get("predicho_sombra")
        and float(e.get("span_lying_sombra_max_s", 0.0)) >= PERSISTENCIA_S
    ]
    falsas = [
        e
        for e in eventos
        if e.get("label") == "not_fallen" and e.get("alerta_permanencia")
    ]
    acreditados = [
        float(e.get("acreditado_max_s", 0.0)) for e in alertantes_fijo
    ]

    return {
        "detector": detector,
        "conjunto_fijo": {
            "alertas": len(alertantes_fijo),
            "n": len(eventos_fijo),
            "alerting_ids": sorted(str(e["event_id"]) for e in alertantes_fijo),
            "mediana_acreditado_s_alertantes": (
                round(statistics.median(acreditados), 3) if acreditados else None
            ),
        },
        "propio_evaluable": {
            "alertas": sum(1 for e in propios if e.get("alerta_permanencia")),
            "n": len(propios),
        },
        "falsas_alertas": {
            "total": len(falsas),
            "por_dataset": dict(sorted(Counter(
                str(e.get("dataset", "unknown")) for e in falsas
            ).items())),
            "por_superficie": dict(sorted(Counter(
                superficie_desde_evento(
                    str(e["event_id"]), str(e.get("dataset", "unknown"))
                )
                for e in falsas
            ).items())),
        },
        "guarda": veredicto_guarda(len(alertantes_fijo)),
    }


def _gestor_bilateral(clase_evaluador) -> _PermanenciaVariante:
    """Fresh per-event bilateral permanence manager (calibration wiring)."""
    return _PermanenciaVariante(
        _criterios(60.0, 1.1),
        clase_evaluador,
        persistence_s=PERSISTENCIA_S,
        rearm_s=2.0,
        max_gap_s=0.5,
        tolerar_huecos=True,
    )


def _evaluar_configuracion(payload: dict[str, Any]) -> dict[str, Any]:
    """Replay all events under one detector config (fresh motor per event).

    For BASE (``incluir_variantes=True``) the same single motor replay feeds
    the 9 isolated bilateral variants; the guard manager IS the current
    (35.0, 0.4) variant, so no motor replay is duplicated.
    """
    nombre = payload["nombre"]
    overlay = payload["overlay"]
    conjunto_fijo = set(payload["conjunto_fijo"])
    incluir_variantes = bool(payload.get("incluir_variantes"))

    if incluir_variantes:
        variantes = generar_variantes_bilaterales()
        nombres_gestores = [v["nombre"] for v in variantes]
        guardia = next(
            v["nombre"] for v in variantes
            if v["trunk_deg"] == 35.0 and v["aspect_min"] == 0.4
        )
    else:
        variantes = []
        nombres_gestores = ["_guardia"]
        guardia = "_guardia"

    cache_dir = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    filas_por_gestor: dict[str, list[dict[str, Any]]] = {
        n: [] for n in nombres_gestores
    }

    for ruta in rutas:
        header, frames = _read_event_cache(
            ruta, cache_id=CACHE_DEFINITIVA_ID, split=SPLIT
        )
        event_id = str(header["event_id"])
        dataset = str(header.get("dataset", "unknown"))
        label = str(header.get("label", ""))
        motor = motor_con_overlay(overlay)

        if incluir_variantes:
            gestores = {
                v["nombre"]: _gestor_bilateral(v["clase_evaluador"])
                for v in variantes
            }
        else:
            gestores = {"_guardia": _gestor_bilateral(_EvaluadorBilateral)}

        estado = {
            n: {"alerta": False, "acreditado_max_s": 0.0}
            for n in nombres_gestores
        }
        predicho_sombra = False
        span_por_track: dict[int, list[int]] = {}

        for frame in frames:
            ts = int(frame["timestamp_ns"])
            detecciones = tuple(
                _detection_from_record(record)
                for record in frame.get("detections", [])
            )
            update = motor.update(
                detecciones, event_ns=ts, session_id=event_id
            )
            if update.fall.event is not None:
                predicho_sombra = True
            for track in update.tracks:
                if (
                    track.raw_posture is not None
                    and track.raw_posture.posture.value == "LYING"
                ):
                    rango = span_por_track.setdefault(track.track_id, [ts, ts])
                    rango[1] = ts
            for nombre_gestor, gestor in gestores.items():
                resultados = gestor.actualizar(
                    update.tracks, event_ns=ts, session_id=event_id
                )
                est = estado[nombre_gestor]
                for track in update.tracks:
                    resultado = resultados.get(track.track_id)
                    if resultado is None:
                        continue
                    est["acreditado_max_s"] = max(
                        est["acreditado_max_s"],
                        resultado.actualizacion.credited_ns / 1e9,
                    )
                    if resultado.actualizacion.alert is not None:
                        est["alerta"] = True

        span_max_s = 0.0
        for inicio, fin in span_por_track.values():
            span_max_s = max(span_max_s, (fin - inicio) / 1e9)

        for nombre_gestor in nombres_gestores:
            est = estado[nombre_gestor]
            filas_por_gestor[nombre_gestor].append(
                {
                    "event_id": event_id,
                    "dataset": dataset,
                    "label": label,
                    "predicho_sombra": predicho_sombra,
                    "span_lying_sombra_max_s": round(span_max_s, 3),
                    "alerta_permanencia": est["alerta"],
                    "acreditado_max_s": round(est["acreditado_max_s"], 3),
                }
            )

    resultado: dict[str, Any] = {
        "nombre": nombre,
        "overlay": overlay,
        "resumen": resumir_eventos(filas_por_gestor[guardia], conjunto_fijo),
    }
    if incluir_variantes:
        resultado["variantes"] = {
            v["nombre"]: {
                "trunk_deg": v["trunk_deg"],
                "aspect_min": v["aspect_min"],
                "resumen": resumir_eventos(
                    filas_por_gestor[v["nombre"]], conjunto_fijo
                ),
            }
            for v in variantes
        }
    return resultado


def _cargar_conjunto_fijo() -> tuple[list[str], str]:
    informe = json.loads(INFORME_PROVISIONAL.read_text(encoding="utf-8"))
    eventos = informe["eventos_por_variante"][VARIANTE_PROVISIONAL]
    ids = extraer_conjunto_fijo(eventos)
    hash_ids = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    return ids, hash_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="O6 permanence guard + isolated bilateral variants (S25/T43)."
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--salida-json", type=Path, default=SALIDA_JSON)
    args = parser.parse_args(argv)

    inicio = time.time()
    conjunto_fijo_ids, hash_conjunto_fijo = _cargar_conjunto_fijo()
    if len(conjunto_fijo_ids) != FIJO_ESPERADO_N:
        print(
            f"ABORT: fixed set has {len(conjunto_fijo_ids)} ids, expected "
            f"{FIJO_ESPERADO_N}; no output written.",
            file=sys.stderr,
        )
        return 2

    payloads = [
        {
            "nombre": cfg["nombre"],
            "overlay": cfg["overlay"],
            "conjunto_fijo": conjunto_fijo_ids,
            "incluir_variantes": cfg["nombre"] == "BASE",
        }
        for cfg in CONFIGURACIONES_DETECTOR
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        resultados = list(pool.map(_evaluar_configuracion, payloads))

    por_nombre = {r["nombre"]: r for r in resultados}
    base = por_nombre["BASE"]["resumen"]
    detector_base = {k: base["detector"][k] for k in ("tp", "fp", "fn", "tn")}
    alertas_base = base["conjunto_fijo"]["alertas"]
    if detector_base != DETECTOR_ESPERADO_BASE or alertas_base != FIJO_ESPERADO_ALERTAS_BASE:
        print(
            "ABORT baseline sanity failed: "
            f"detector={detector_base} (expected {DETECTOR_ESPERADO_BASE}); "
            f"fixed-set bilateral alerts={alertas_base} "
            f"(expected {FIJO_ESPERADO_ALERTAS_BASE}); no output written.",
            file=sys.stderr,
        )
        return 2

    pared_s = round(time.time() - inicio, 3)
    variantes_base = por_nombre["BASE"].get("variantes", {})

    informe: dict[str, Any] = {
        "schema_version": 1,
        "task": "S25/T43 O6 permanence guard + isolated bilateral variants",
        "split": SPLIT,
        "cache_id": CACHE_DEFINITIVA_ID,
        "cache_root": str(CACHE_ROOT),
        "persistencia_s": PERSISTENCIA_S,
        "definiciones": {
            "detector_configs": CONFIGURACIONES_DETECTOR,
            "permanence_under_test": (
                "Current bilateral variant exactly as in "
                "calibrar_permanencia.py: _EvaluadorBilateral umbral 35.0 / "
                "aspect 0.4 over _criterios(60.0, 1.1), persistence_s=3.0, "
                "rearm_s=2.0, max_gap_s=0.5, tolerar_huecos=True semantics AS "
                "IMPLEMENTED by the existing PermanenciaMultiTrack/FloorTimer "
                "in src (imported read-only via _PermanenciaVariante from "
                "experiments.permanencia.calibrar_permanencia; brief absences "
                "keep the episode but credit no time — not changed). Imports "
                "used: PERSISTENCIA_S, _EvaluadorBilateral, _PermanenciaVariante, "
                "_criterios from experiments.permanencia.calibrar_permanencia; "
                "motor_con_overlay from experiments.s25_motor.trazar_cache_tracks; "
                "_read_event_cache/_detection_from_record from "
                "evaluar_reglas_cacheadas. No bilateral logic copied."
            ),
            "fixed_set": (
                "217 event_ids from the PROVISIONAL informe "
                "(experiments/permanencia/salidas/calibracion_train.json, "
                "eventos_por_variante['bilateral_sombra_35_0.4']): label fall + "
                "predicho_sombra + span_lying_sombra_max_s>=3.0. Frozen input; "
                "never recomputed from candidate results."
            ),
            "own_evaluable": (
                "Per config (secondary): fall + predicho_sombra(config) + "
                "span_lying_sombra_max_s>=3.0 under that config's own shadow replay."
            ),
            "false_alerts": (
                "label not_fallen events with any permanence alert; broken down "
                "by dataset and by FallVision surface token parsed from "
                "event_id: nf_raw_b->cama, nf_raw_c->silla, nf_raw_s->de_pie; "
                "events without an nf_raw_<b|c|s> token are keyed by dataset "
                "in por_superficie."
            ),
            "guard": (
                "Fixed-set alerts >= 192 (= definitive baseline 194 - 2) — "
                "primary interpretation; both comparisons (vs 194 definitive "
                "baseline, primary, and vs 193 provisional reference) are "
                "reported and the verdict key `pasa_guarda` uses >= 192. "
                "The provisional reading would be >= 191 (= 193 - 2)."
            ),
            "variant_grid": (
                "Under BASE detector {} only: trunk {30,35,40} x aspect "
                "{0.4,0.6,0.8} = 9 evaluator variants (subclasses of the "
                "calibration _EvaluadorBilateral pattern with class attrs; "
                "criteria _criterios(60.0,1.1) unchanged otherwise), fed from "
                "the SAME single baseline motor replay (one motor pass per "
                "event, tracks fed to all 9 managers in the same loop; the "
                "guard manager is the current 35.0/0.4 variant)."
            ),
            "baseline_sanity": (
                "BASE detector must reproduce TP341/FP58/FN52/TN201 and "
                "fixed-set bilateral alerts 194 on the definitive cache; "
                "otherwise the run aborts without writing output."
            ),
            "detector_primary_criterion": (
                "predicho_sombra = any frame with top-level "
                "update.fall.event is not None (calibrar/permanencia primary "
                "criterion); span_lying per track from raw LYING first-last, "
                "same proxy as calibrar_permanencia."
            ),
        },
        "conjunto_fijo": {
            "n": len(conjunto_fijo_ids),
            "hash_sha256_ids_ordenados": hash_conjunto_fijo,
            "ids": conjunto_fijo_ids,
            "fuente": str(INFORME_PROVISIONAL),
            "variante_fuente": VARIANTE_PROVISIONAL,
        },
        "baseline_sanity": {
            "detector_esperado": DETECTOR_ESPERADO_BASE,
            "detector_observado": detector_base,
            "alertas_fijas_esperadas": FIJO_ESPERADO_ALERTAS_BASE,
            "alertas_fijas_observadas": alertas_base,
            "superada": True,
        },
        "configuraciones": {
            r["nombre"]: {
                "overlay": r["overlay"],
                "detector": r["resumen"]["detector"],
                "conjunto_fijo_alertas": r["resumen"]["conjunto_fijo"]["alertas"],
                "conjunto_fijo_n": r["resumen"]["conjunto_fijo"]["n"],
                "conjunto_fijo_alerting_ids": r["resumen"]["conjunto_fijo"][
                    "alerting_ids"
                ],
                "mediana_acreditado_s_alertantes_fijo": r["resumen"][
                    "conjunto_fijo"
                ]["mediana_acreditado_s_alertantes"],
                "propio_evaluable_alertas": r["resumen"]["propio_evaluable"][
                    "alertas"
                ],
                "propio_evaluable_n": r["resumen"]["propio_evaluable"]["n"],
                "falsas_alertas": r["resumen"]["falsas_alertas"],
                "guarda": r["resumen"]["guarda"],
            }
            for r in resultados
        },
        "variantes_bilaterales_base": {
            nombre: {
                "trunk_deg": datos["trunk_deg"],
                "aspect_min": datos["aspect_min"],
                "conjunto_fijo_alertas": datos["resumen"]["conjunto_fijo"][
                    "alertas"
                ],
                "propio_evaluable_alertas": datos["resumen"]["propio_evaluable"][
                    "alertas"
                ],
                "propio_evaluable_n": datos["resumen"]["propio_evaluable"]["n"],
                "falsas_alertas": datos["resumen"]["falsas_alertas"],
                "guarda": datos["resumen"]["guarda"],
                "mediana_acreditado_s_alertantes_fijo": datos["resumen"][
                    "conjunto_fijo"
                ]["mediana_acreditado_s_alertantes"],
            }
            for nombre, datos in sorted(variantes_base.items())
        },
        "workers": args.workers,
        "wall_time_s": pared_s,
    }

    args.salida_json.parent.mkdir(parents=True, exist_ok=True)
    args.salida_json.write_text(
        json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    for cfg in CONFIGURACIONES_DETECTOR:
        datos = informe["configuraciones"][cfg["nombre"]]
        pasa = "PASS" if datos["guarda"]["pasa_guarda"] else "FAIL"
        det = datos["detector"]
        print(
            f"{cfg['nombre']}: detector TP{det['tp']}/FP{det['fp']}/FN{det['fn']}/TN{det['tn']} "
            f"fijo {datos['conjunto_fijo_alertas']}/{datos['conjunto_fijo_n']} "
            f"propio {datos['propio_evaluable_alertas']}/{datos['propio_evaluable_n']} "
            f"falsas {datos['falsas_alertas']['total']} guarda={pasa} "
            f"(>=192; d194={datos['guarda']['delta_vs_194']:+d} d193={datos['guarda']['delta_vs_193']:+d})"
        )
    print("variantes bilaterales (BASE):")
    for nombre, datos in sorted(informe["variantes_bilaterales_base"].items()):
        print(
            f"  {nombre}: fijo {datos['conjunto_fijo_alertas']} "
            f"propio {datos['propio_evaluable_alertas']}/{datos['propio_evaluable_n']} "
            f"falsas {datos['falsas_alertas']['total']} "
            f"por_superficie={datos['falsas_alertas']['por_superficie']}"
        )
    print(f"json={args.salida_json}")
    print(f"wall_time_s={pared_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
