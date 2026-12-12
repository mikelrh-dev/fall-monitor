"""S27: replay of the experimental src/ flag variants over C2.

Evaluates, on the definitive train cache (read-only, 670 events), the
variants implemented behind default-off flags:

* S-E conditional confirmation (fall.conditional_confirmation_*):
  R1 (recumbent only, +125 ms), R3 (recumbent or no prior upright,
  +125 ms / +250 ms).
* F5 geometry (posture.lying_score_* continuous score with floors
  -0.15/-0.30; posture.lying_wins_side_conflict with trunk margins
  0.0/0.2). Hysteresis was refuted by the margin diagnosis and is not
  implemented.
* S-B transition sequence (fall.transition_*): samples/span
  (2, 0 ms), (2, 125 ms), (3, 125 ms).

Plus the C2 anchor (overlay {}), which must reproduce TP352/FP47/FN41/
TN212 exactly or the run aborts without writing outputs -- this also
pins flags-off equivalence at replay scale. Reuses barrido_o4 replay
machinery and microactivacion_s27 gate/Pareto helpers. Grouped G1/G2
validation is NOT independent validation of the YOLO model (the cache
derives from a model trained on this train split).

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s27/variantes_s27.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.barrido_o4 import (  # noqa: E402
    CACHE_DEFINITIVA_ID,
    CACHE_ROOT,
    N_EVENTOS_ESPERADOS,
    SPLIT,
    _config_desde_overlay,
    _evaluar_configuracion,
    _inicializar_worker,
)
from experiments.s25_motor.validacion_agrupada_o5 import clave_g2  # noqa: E402
from experiments.s27.microactivacion_s27 import (  # noqa: E402
    cargar_cabeceras,
    clasificar_configuracion,
    clasificar_dominancia,
    evaluar_puerta,
    eventos_incrementales,
    verificar_ancla,
)

SALIDA_JSON = ROOT / "experiments" / "s27" / "salidas" / "variantes_s27.json"
SALIDA_CSV = ROOT / "experiments" / "s27" / "salidas" / "variantes_s27.csv"

VARIANTES: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("se_r1_125", {"fall": {
        "conditional_confirmation_enabled": True,
        "conditional_confirmation_extra_ns": 125_000_000,
        "conditional_confirmation_on_recumbent": True,
    }}),
    ("se_r3_125", {"fall": {
        "conditional_confirmation_enabled": True,
        "conditional_confirmation_extra_ns": 125_000_000,
        "conditional_confirmation_on_recumbent": True,
        "conditional_confirmation_on_no_prior_upright": True,
    }}),
    ("se_r3_250", {"fall": {
        "conditional_confirmation_enabled": True,
        "conditional_confirmation_extra_ns": 250_000_000,
        "conditional_confirmation_on_recumbent": True,
        "conditional_confirmation_on_no_prior_upright": True,
    }}),
    ("geo_score_f15", {"posture": {
        "lying_score_enabled": True,
        "lying_score_tau": 0.0,
        "lying_score_floor": -0.15,
    }}),
    ("geo_score_f30", {"posture": {
        "lying_score_enabled": True,
        "lying_score_tau": 0.0,
        "lying_score_floor": -0.30,
    }}),
    ("geo_conflicto_m0", {"posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    }}),
    ("geo_conflicto_m02", {"posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.2,
    }}),
    ("sb_s2_span0", {"fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
    }}),
    ("sb_s2_span125", {"fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 125_000_000,
    }}),
    ("sb_s3_span125", {"fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 3,
        "transition_min_lying_span_ns": 125_000_000,
    }}),
)

ETIQUETAS_ESPERADAS: tuple[str, ...] = ("ancla_c2",) + tuple(
    etiqueta for etiqueta, _ in VARIANTES
)


def _fusionar(*overlays: Mapping[str, Any]) -> dict[str, Any]:
    fusion: dict[str, Any] = {}
    for overlay in overlays:
        for seccion, campos in overlay.items():
            fusion.setdefault(seccion, {}).update(campos)
    return fusion


_SCORE30 = {"posture": {
    "lying_score_enabled": True, "lying_score_tau": 0.0,
    "lying_score_floor": -0.30,
}}
_SCORE15 = {"posture": {
    "lying_score_enabled": True, "lying_score_tau": 0.0,
    "lying_score_floor": -0.15,
}}
_CONFLICTO = {"posture": {
    "lying_wins_side_conflict": True,
    "lying_conflict_min_trunk_margin": 0.0,
}}
_SE_R3_125 = {"fall": {
    "conditional_confirmation_enabled": True,
    "conditional_confirmation_extra_ns": 125_000_000,
    "conditional_confirmation_on_recumbent": True,
    "conditional_confirmation_on_no_prior_upright": True,
}}
_SB_S2_SPAN0 = {"fall": {
    "transition_sequence_enabled": True,
    "transition_min_lying_samples": 2,
    "transition_min_lying_span_ns": 0,
}}
_SC_REC005 = {"fall": {
    "recumbent_min_descent_ratio": 0.05,
    "min_descent_ratio": 0.005,
    "min_shoulder_speed_ratio_per_s": 0.2,
}}
_SC_REC01_P = {"fall": {
    "recumbent_min_descent_ratio": 0.1,
    "min_descent_ratio": 0.005,
    "min_shoulder_speed_ratio_per_s": 0.5,
}}

COMBINACIONES: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("c1_score30_conflicto", _fusionar(_SCORE30, _CONFLICTO)),
    ("c2_score15_conflicto", _fusionar(_SCORE15, _CONFLICTO)),
    ("c3_score30_conflicto_sb", _fusionar(_SCORE30, _CONFLICTO, _SB_S2_SPAN0)),
    ("c4_score30_se", _fusionar(_SCORE30, _SE_R3_125)),
    ("c5_score30_conflicto_se", _fusionar(_SCORE30, _CONFLICTO, _SE_R3_125)),
    ("c6_score30_sc_rec005", _fusionar(_SCORE30, _SC_REC005)),
    ("c7_score15_sc_rec01p", _fusionar(_SCORE15, _SC_REC01_P)),
    ("c8_conflicto_sb", _fusionar(_CONFLICTO, _SB_S2_SPAN0)),
)

ETIQUETAS_COMBINACIONES: tuple[str, ...] = ("ancla_c2",) + tuple(
    etiqueta for etiqueta, _ in COMBINACIONES
)


def generar_configuraciones_variantes() -> list[dict[str, Any]]:
    """Anchor C2 first, then one config per S27 flag variant."""
    configuraciones = [_config_desde_overlay(0, {})]
    configuraciones[0]["etiqueta"] = "ancla_c2"
    for etiqueta, overlay in VARIANTES:
        configuracion = _config_desde_overlay(
            len(configuraciones), dict(overlay)
        )
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    return configuraciones


def generar_configuraciones_combinaciones() -> list[dict[str, Any]]:
    """Anchor C2 first, then the bounded F6 combinations."""
    configuraciones = [_config_desde_overlay(0, {})]
    configuraciones[0]["etiqueta"] = "ancla_c2"
    for etiqueta, overlay in COMBINACIONES:
        configuracion = _config_desde_overlay(
            len(configuraciones), dict(overlay)
        )
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    return configuraciones


def _metricas_derivadas(metricas: Mapping[str, Any]) -> dict[str, float]:
    tp, fp, fn, tn = (int(metricas[k]) for k in ("tp", "fp", "fn", "tn"))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    especificidad = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    f2 = (
        5 * precision * recall / (4 * precision + recall)
        if 4 * precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "especificidad": especificidad,
        "f1": f1,
        "f2": f2,
    }


def _por_dataset(
    etiquetas: Sequence[str],
    datasets: Sequence[str],
    predicciones: Sequence[bool],
) -> dict[str, dict[str, int]]:
    por_dataset: dict[str, dict[str, int]] = {}
    for etiqueta, dataset, prediccion in zip(etiquetas, datasets, predicciones):
        conteos = por_dataset.setdefault(
            dataset, {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0}
        )
        if etiqueta == "mixed":
            conteos["mixed"] += 1
        elif etiqueta == "fall":
            conteos["tp" if prediccion else "fn"] += 1
        else:
            conteos["fp" if prediccion else "tn"] += 1
    return por_dataset


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S27: replay de variantes experimentales (S-E, geometria F5, "
            "S-B) sobre la cache definitiva train, contra el ancla C2."
        )
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--conjunto",
        choices=("variantes", "combinaciones"),
        default="variantes",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers debe ser >= 1")

    cache_dir = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos; "
            "variantes abortada.",
            file=sys.stderr,
        )
        return 1

    if args.conjunto == "combinaciones":
        configuraciones = generar_configuraciones_combinaciones()
        SALIDA_JSON = (
            ROOT / "experiments" / "s27" / "salidas" / "combinaciones_s27.json"
        )
        SALIDA_CSV = (
            ROOT / "experiments" / "s27" / "salidas" / "combinaciones_s27.csv"
        )
    else:
        configuraciones = generar_configuraciones_variantes()
    inicio = time.perf_counter()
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
        resultado_ancla = futuros[0].result()
        if not verificar_ancla(resultado_ancla.get("metricas")):
            for futuro in futuros[1:]:
                futuro.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(
                "ERROR: el ancla C2 no reproduce lo esperado; observado "
                f"{resultado_ancla.get('metricas')}. Abortada sin salidas.",
                file=sys.stderr,
            )
            return 1
        resultados = [resultado_ancla] + [
            futuro.result() for futuro in futuros[1:]
        ]
    finally:
        pool.shutdown(wait=True)
    duracion = time.perf_counter() - inicio

    if any(r["error"] is not None for r in resultados):
        print(
            "ERROR: hay errores de replay: "
            f"{[(r['config_id'], r['error']) for r in resultados if r['error']]}. "
            "Abortada sin salidas.",
            file=sys.stderr,
        )
        return 1

    event_ids = list(resultados[0]["event_ids"])
    cabeceras = cargar_cabeceras(rutas)
    etiquetas = [str(cabeceras[e].get("label") or "") for e in event_ids]
    datasets = [str(cabeceras[e].get("dataset") or "unknown") for e in event_ids]
    grupos_g1 = [str(cabeceras[e]["group"]) for e in event_ids]
    claves_g2 = [
        clave_g2(event_id, dataset, grupo)
        for event_id, dataset, grupo in zip(event_ids, datasets, grupos_g1)
    ]
    y_true: list[bool | None] = [
        True if t == "fall" else False if t == "not_fallen" else None
        for t in etiquetas
    ]
    indices = [i for i, y in enumerate(y_true) if y is not None]
    referencia = [
        bool(resultados[0]["predicciones_evento"][e]) for e in event_ids
    ]

    derivadas = {
        r["config_id"]: _metricas_derivadas(r["metricas"]) for r in resultados
    }
    dominancia = clasificar_dominancia(
        {
            cid: {
                "recall": d["recall"],
                "precision": d["precision"],
            }
            for cid, d in derivadas.items()
        }
    )

    filas: list[dict[str, Any]] = []
    for config, resultado in zip(configuraciones, resultados):
        metricas = resultado["metricas"]
        pred = [bool(resultado["predicciones_evento"][e]) for e in event_ids]
        gate_g1 = evaluar_puerta(
            "G1_grupo_cabecera", metricas, grupos_g1, y_true, pred, referencia, indices
        )
        gate_g2 = evaluar_puerta(
            "G2_actor_estricto", metricas, claves_g2, y_true, pred, referencia, indices
        )
        pasa = bool(gate_g1["pasa"] and gate_g2["pasa"])
        dominada = dominancia[resultado["config_id"]]["dominada"]
        filas.append(
            {
                "config_id": resultado["config_id"],
                "etiqueta": config["etiqueta"],
                "overlay": config["overlay"],
                "metricas": dict(metricas),
                "derivadas": derivadas[resultado["config_id"]],
                "por_dataset": resultado["por_dataset"],
                "incremental_vs_c2": eventos_incrementales(
                    etiquetas, referencia, pred, event_ids
                ),
                "gate": {
                    "g1": gate_g1,
                    "g2": gate_g2,
                    "pasa_ambos": pasa,
                },
                "pareto": dominancia[resultado["config_id"]],
                "clase": clasificar_configuracion(pasa, dominada),
                "predicciones_evento": pred,
                "duracion_s": resultado.get("duracion_s"),
            }
        )

    payload = {
        "metadata": {
            "descripcion": (
                "S27 variantes src/ (S-E, F5 geometria, S-B) vs ancla C2 "
                "sobre la cache definitiva train; puerta S25 G1+G2 "
                "(componente detector, sin seleccion anidada); Pareto "
                "recall/precision. La validacion agrupada no es "
                "validacion independiente del YOLO (train in-sample)."
            ),
            "cache_id": CACHE_DEFINITIVA_ID,
            "split": SPLIT,
            "n_eventos": len(event_ids),
            "event_ids": event_ids,
            "duracion_total_s": duracion,
            "workers": args.workers,
        },
        "resultados": filas,
        "frontera_pareto": [
            f["config_id"] for f in filas if f["pareto"]["frontera"]
        ],
    }
    SALIDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    with SALIDA_CSV.open("w", newline="", encoding="utf-8") as fichero:
        writer = csv.writer(fichero)
        writer.writerow(
            [
                "etiqueta", "clase", "tp", "fp", "fn", "tn", "precision",
                "recall", "especificidad", "f1", "f2", "gate_pasa",
                "recuperados", "perdidos", "nuevos_fp",
            ]
        )
        for fila in filas:
            m, d = fila["metricas"], fila["derivadas"]
            inc = fila["incremental_vs_c2"]
            writer.writerow(
                [
                    fila["etiqueta"], fila["clase"], m["tp"], m["fp"],
                    m["fn"], m["tn"], round(d["precision"], 4),
                    round(d["recall"], 4), round(d["especificidad"], 4),
                    round(d["f1"], 4), round(d["f2"], 4),
                    fila["gate"]["pasa_ambos"],
                    len(inc["recuperados_tp"]), len(inc["perdidos_tp"]),
                    len(inc["nuevos_fp"]),
                ]
            )
    for fila in filas:
        m, d = fila["metricas"], fila["derivadas"]
        inc = fila["incremental_vs_c2"]
        print(
            f"{fila['etiqueta']:18s} {fila['clase']:11s} "
            f"TP{m['tp']:3d} FP{m['fp']:3d} FN{m['fn']:3d} TN{m['tn']:3d} "
            f"P{d['precision']:.4f} R{d['recall']:.4f} F1{d['f1']:.4f} "
            f"F2{d['f2']:.4f} gate={fila['gate']['pasa_ambos']} "
            f"+{len(inc['recuperados_tp'])}/-{len(inc['perdidos_tp'])}"
            f"/fp+{len(inc['nuevos_fp'])}"
        )
    print(f"OK {len(filas)} configs en {duracion:.1f}s -> {SALIDA_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
