"""S29/F1: recalibración OFAT acotada sobre la base experimental c8gap.

Rejilla cerrada registrada en el plan previo (docs/INFORME_PROGRESO.md,
"S29-F1 / plan previo" y odd/tasks/fall-rule-engine-s29.md): 3 anclas en la
misma corrida (C2 con overlay {}, referencia c8 y base c8gap) más 18
variantes OFAT que cambian UN campo sobre la base c8gap. Sin cambios en
``src/``: todo es un overlay validado sobre ``configs/visor_prueba.json``
con la maquinaria del barrido S25; los anclas deben reproducir exactamente
C2 TP352/FP47/FN41/TN212, c8 TP357/FP52/FN36/TN207 y c8gap
TP359/FP52/FN34/TN207 (mixed18 en todas), o la corrida aborta sin escribir
salidas. Los errores de replay se registran y terminan con código distinto
de cero sin escribir salidas.

Métricas por configuración: confusión y derivadas (P/R/especificidad/F1/F2),
por dataset, incrementales por evento contra C2 y contra c8gap, puerta S25
G1/G2 contra C2, dominancia Pareto y clase. Si las cabeceras de caché
llevan un campo ``escenario``/``scenario`` se agrupan también TP/FP/FN/TN
por escenario; si no, se registra ``escenario_disponible=false`` (sin
inventarlo).

Ejecutar desde la raíz del repositorio (solo CPU, <=4 workers, BLAS a 1):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s29/recalibracion_s29.py --workers 4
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
    calcular_metricas,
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
from experiments.s27.variantes_s27 import (  # noqa: E402
    _fusionar,
    _metricas_derivadas,
)

SALIDA_JSON = (
    ROOT / "experiments" / "s29" / "salidas" / "recalibracion_s29.json"
)
SALIDA_CSV = (
    ROOT / "experiments" / "s29" / "salidas" / "recalibracion_s29.csv"
)

# Anclas congeladas de la misma corrida (S29-F1): si alguna no reproduce,
# no se escribe ninguna salida.
ANCLA_C2_ESPERADA = {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18}
C8_ESPERADA = {"tp": 357, "fp": 52, "fn": 36, "tn": 207, "mixed": 18}
C8GAP_ESPERADA = {"tp": 359, "fp": 52, "fn": 34, "tn": 207, "mixed": 18}

_C8_OVERLAY: dict[str, Any] = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
    },
}

_C8GAP_OVERLAY: dict[str, Any] = _fusionar(
    _C8_OVERLAY, {"fall": {"max_gap_ns": 750_000_000}}
)

ANCLAS: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("ancla_c2", {}),
    ("ref_c8", _C8_OVERLAY),
    ("base_c8gap", _C8GAP_OVERLAY),
)

# Rejilla OFAT cerrada del plan previo: cada variante cambia UN campo de la
# base c8gap. Etiquetas cortas y estables; el mapeo campo=valor completo se
# documenta en el payload (metadata.mapeo_campo_valor).
OFAT_VARIANTES: tuple[dict[str, Any], ...] = (
    {"etiqueta": "lc125", "seccion": "fall",
     "campo": "lying_confirmation_ns", "valor": 125_000_000},
    {"etiqueta": "lc250", "seccion": "fall",
     "campo": "lying_confirmation_ns", "valor": 250_000_000},
    {"etiqueta": "trunk20", "seccion": "posture",
     "campo": "lying_trunk_min_deg", "valor": 20.0},
    {"etiqueta": "trunk30", "seccion": "posture",
     "campo": "lying_trunk_min_deg", "valor": 30.0},
    {"etiqueta": "aspect07", "seccion": "posture",
     "campo": "lying_bbox_aspect_min", "valor": 0.7},
    {"etiqueta": "aspect09", "seccion": "posture",
     "campo": "lying_bbox_aspect_min", "valor": 0.9},
    {"etiqueta": "unknown1250", "seccion": "fall",
     "campo": "candidate_unknown_tolerance_ns", "valor": 1_250_000_000},
    {"etiqueta": "unknown5000", "seccion": "fall",
     "campo": "candidate_unknown_tolerance_ns", "valor": 5_000_000_000},
    {"etiqueta": "recovery0", "seccion": "fall",
     "campo": "candidate_recovery_tolerance_ns", "valor": 0},
    {"etiqueta": "recovery1500", "seccion": "fall",
     "campo": "candidate_recovery_tolerance_ns", "valor": 1_500_000_000},
    {"etiqueta": "timeout2000", "seccion": "fall",
     "campo": "candidate_timeout_ns", "valor": 2_000_000_000},
    {"etiqueta": "timeout8000", "seccion": "fall",
     "campo": "candidate_timeout_ns", "valor": 8_000_000_000},
    {"etiqueta": "posegap0", "seccion": "fall",
     "campo": "pose_gap_tolerance_ns", "valor": 0},
    {"etiqueta": "posegap5000", "seccion": "fall",
     "campo": "pose_gap_tolerance_ns", "valor": 5_000_000_000},
    {"etiqueta": "hits1", "seccion": "tracking",
     "campo": "multi_track_min_hits", "valor": 1},
    {"etiqueta": "hits3", "seccion": "tracking",
     "campo": "multi_track_min_hits", "valor": 3},
    {"etiqueta": "miniou01", "seccion": "tracking",
     "campo": "min_iou", "valor": 0.1},
    {"etiqueta": "shift20", "seccion": "tracking",
     "campo": "max_center_shift", "valor": 2.0},
)

ETIQUETAS_ESPERADAS: tuple[str, ...] = tuple(
    etiqueta for etiqueta, _ in ANCLAS
) + tuple(variante["etiqueta"] for variante in OFAT_VARIANTES)

CAMPOS_ESCENARIO: tuple[str, ...] = ("escenario", "scenario")


def overlay_de_variante(variante: Mapping[str, Any]) -> dict[str, Any]:
    """c8gap overlay with exactly one field replaced by the OFAT value."""
    return _fusionar(
        _C8GAP_OVERLAY,
        {variante["seccion"]: {variante["campo"]: variante["valor"]}},
    )


def generar_configuraciones() -> list[dict[str, Any]]:
    """C2 anchor, c8 reference, c8gap base, then the 18 OFAT variants."""
    configuraciones: list[dict[str, Any]] = []
    for etiqueta, overlay in ANCLAS:
        configuracion = _config_desde_overlay(len(configuraciones), dict(overlay))
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    for variante in OFAT_VARIANTES:
        configuracion = _config_desde_overlay(
            len(configuraciones), overlay_de_variante(variante)
        )
        configuracion["etiqueta"] = variante["etiqueta"]
        configuraciones.append(configuracion)
    return configuraciones


def mapeo_campo_valor() -> dict[str, str]:
    """Etiqueta corta -> ``seccion.campo=valor`` (documentado en el payload)."""
    return {
        variante["etiqueta"]: (
            f"{variante['seccion']}.{variante['campo']}={variante['valor']}"
        )
        for variante in OFAT_VARIANTES
    }


def _escenario_de_cabecera(cabecera: Mapping[str, Any]) -> str | None:
    for campo in CAMPOS_ESCENARIO:
        if campo in cabecera:
            return str(cabecera[campo])
    return None


def agrupar_escenarios(
    cabeceras: Mapping[str, Mapping[str, Any]],
    event_ids: Sequence[str],
) -> tuple[dict[str, list[int]] | None, int]:
    """{escenario: [indices]} from cache headers, or None when absent.

    Returns ``(grupos, n_sin_campo)``. When no header carries the field the
    grouping is None (never invented); when only some do, the missing ones
    are grouped under the empty label and counted in ``n_sin_campo``.
    """
    valores = [_escenario_de_cabecera(cabeceras[event_id]) for event_id in event_ids]
    if all(valor is None for valor in valores):
        return None, len(valores)
    grupos: dict[str, list[int]] = {}
    for indice, valor in enumerate(valores):
        grupos.setdefault(valor if valor is not None else "", []).append(indice)
    return grupos, sum(1 for valor in valores if valor is None)


def _coincide(
    metricas: Mapping[str, Any] | None, esperado: Mapping[str, int]
) -> bool:
    return metricas is not None and all(
        metricas.get(clave) == valor for clave, valor in esperado.items()
    )


def _registrar_ancla(
    etiqueta: str,
    overlay: Mapping[str, Any],
    esperado: Mapping[str, int],
    observado: Mapping[str, Any] | None,
    reproduce: bool,
) -> dict[str, Any]:
    return {
        "etiqueta": etiqueta,
        "overlay": dict(overlay),
        "esperado": dict(esperado),
        "observado": None if observado is None else dict(observado),
        "reproduce": reproduce,
    }


def _resumen_fila(fila: Mapping[str, Any]) -> str:
    metricas = fila["metricas"]
    derivadas = fila["derivadas"]
    incremental = fila["incremental_vs_c8gap"]
    return (
        f"{fila['etiqueta']:28s} {fila['clase']:11s} "
        f"TP{metricas['tp']:3d} FP{metricas['fp']:3d} FN{metricas['fn']:3d} "
        f"TN{metricas['tn']:3d} "
        f"P{derivadas['precision']:.4f} R{derivadas['recall']:.4f} "
        f"F1{derivadas['f1']:.4f} F2{derivadas['f2']:.4f} "
        f"gate={fila['gate']['pasa_ambos']} "
        f"+{len(incremental['recuperados_tp'])}"
        f"/-{len(incremental['perdidos_tp'])}"
        f"/fp+{len(incremental['nuevos_fp'])}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S29/F1: recalibración OFAT acotada sobre la base experimental "
            "c8gap (18 variantes de un campo) con anclas C2/c8/c8gap "
            "verificadas en la misma corrida; puerta S25 G1/G2 vs C2, "
            "Pareto y agrupación por escenario si la cabecera la trae."
        )
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers debe ser >= 1")

    cache_dir = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos; abortada.",
            file=sys.stderr,
        )
        return 1

    configuraciones = generar_configuraciones()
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
        resultados_anclas = [futuro.result() for futuro in futuros[:3]]
        ancla_c2, ref_c8, base_c8gap = resultados_anclas
        reproduce_c2 = verificar_ancla(ancla_c2.get("metricas"))
        reproduce_c8 = _coincide(ref_c8.get("metricas"), C8_ESPERADA)
        reproduce_c8gap = _coincide(base_c8gap.get("metricas"), C8GAP_ESPERADA)
        if not (reproduce_c2 and reproduce_c8 and reproduce_c8gap):
            for futuro in futuros[3:]:
                futuro.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(
                "ERROR: ancla C2, referencia c8 o base c8gap no reproducen "
                f"lo esperado; observado ancla={ancla_c2.get('metricas')} "
                f"c8={ref_c8.get('metricas')} "
                f"c8gap={base_c8gap.get('metricas')}. Abortada sin salidas.",
                file=sys.stderr,
            )
            return 1
        resultados = resultados_anclas + [
            futuro.result() for futuro in futuros[3:]
        ]
    finally:
        pool.shutdown(wait=True)
    duracion = time.perf_counter() - inicio

    if any(resultado["error"] is not None for resultado in resultados):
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
    grupos_escenario, n_sin_escenario = agrupar_escenarios(cabeceras, event_ids)

    def _preds(resultado: Mapping[str, Any]) -> list[bool]:
        return [bool(resultado["predicciones_evento"][e]) for e in event_ids]

    predicciones = [_preds(resultado) for resultado in resultados]
    referencia_c2 = predicciones[0]
    referencia_c8gap = predicciones[2]

    derivadas = {
        r["config_id"]: _metricas_derivadas(r["metricas"]) for r in resultados
    }
    dominancia = clasificar_dominancia(
        {
            cid: {"recall": d["recall"], "precision": d["precision"]}
            for cid, d in derivadas.items()
        }
    )
    referencia_c8gap_derivadas = derivadas[resultados[2]["config_id"]]

    filas: list[dict[str, Any]] = []
    for config, resultado, pred in zip(configuraciones, resultados, predicciones):
        metricas = resultado["metricas"]
        gate_g1 = evaluar_puerta(
            "G1_grupo_cabecera", metricas, grupos_g1, y_true, pred, referencia_c2, indices
        )
        gate_g2 = evaluar_puerta(
            "G2_actor_estricto", metricas, claves_g2, y_true, pred, referencia_c2, indices
        )
        pasa = bool(gate_g1["pasa"] and gate_g2["pasa"])
        dominada = dominancia[resultado["config_id"]]["dominada"]
        por_escenario = None
        if grupos_escenario is not None:
            por_escenario = {
                escenario: calcular_metricas(
                    [etiquetas[i] for i in indices_escenario],
                    [pred[i] for i in indices_escenario],
                )
                for escenario, indices_escenario in grupos_escenario.items()
            }
        filas.append(
            {
                "config_id": resultado["config_id"],
                "etiqueta": config["etiqueta"],
                "overlay": config["overlay"],
                "metricas": dict(metricas),
                "derivadas": derivadas[resultado["config_id"]],
                "por_dataset": resultado["por_dataset"],
                "por_escenario": por_escenario,
                "incremental_vs_c2": eventos_incrementales(
                    etiquetas, referencia_c2, pred, event_ids
                ),
                "incremental_vs_c8gap": eventos_incrementales(
                    etiquetas, referencia_c8gap, pred, event_ids
                ),
                "gate": {"g1": gate_g1, "g2": gate_g2, "pasa_ambos": pasa},
                "pareto": dominancia[resultado["config_id"]],
                "clase": clasificar_configuracion(pasa, dominada),
                "predicciones_evento": pred,
                "duracion_s": resultado.get("duracion_s"),
            }
        )

    anclas_payload = [
        _registrar_ancla(
            "ancla_c2", {}, ANCLA_C2_ESPERADA,
            resultados[0]["metricas"], reproduce_c2,
        ),
        _registrar_ancla(
            "ref_c8", _C8_OVERLAY, C8_ESPERADA,
            resultados[1]["metricas"], reproduce_c8,
        ),
        _registrar_ancla(
            "base_c8gap", _C8GAP_OVERLAY, C8GAP_ESPERADA,
            resultados[2]["metricas"], reproduce_c8gap,
        ),
    ]
    metadata: dict[str, Any] = {
        "descripcion": (
            "S29/F1: recalibración OFAT acotada sobre la base experimental "
            "c8gap (18 variantes de un campo) con anclas C2/c8/c8gap en la "
            "misma corrida; puerta S25 G1/G2 vs C2, Pareto, incrementales "
            "vs C2 y c8gap, por dataset y por escenario si la cabecera lo "
            "trae. Sin cambios en src/. La validación agrupada no es "
            "validación independiente del YOLO (train in-sample)."
        ),
        "cache_id": CACHE_DEFINITIVA_ID,
        "split": SPLIT,
        "n_eventos": len(event_ids),
        "event_ids": event_ids,
        "duracion_total_s": duracion,
        "workers": args.workers,
        "n_replays": len(filas),
        "anclas": anclas_payload,
        "ofat_campos": [
            {
                "etiqueta": variante["etiqueta"],
                "campo": f"{variante['seccion']}.{variante['campo']}",
                "valor": variante["valor"],
            }
            for variante in OFAT_VARIANTES
        ],
        "mapeo_campo_valor": mapeo_campo_valor(),
        "escenario_disponible": grupos_escenario is not None,
        "campos_escenario_consultados": list(CAMPOS_ESCENARIO),
    }
    if grupos_escenario is not None:
        metadata["escenarios"] = sorted(grupos_escenario)
        metadata["n_eventos_sin_campo_escenario"] = n_sin_escenario

    payload = {
        "metadata": metadata,
        "resultados": filas,
        "frontera_pareto": [
            fila["config_id"] for fila in filas if fila["pareto"]["frontera"]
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
                "frontera_pareto",
                "f1_delta_vs_c8gap", "f2_delta_vs_c8gap",
                "recuperados_vs_c8gap", "perdidos_vs_c8gap",
                "nuevos_fp_vs_c8gap", "fp_removidos_vs_c8gap",
                "recuperados_vs_c2", "perdidos_vs_c2", "nuevos_fp_vs_c2",
            ]
        )
        for fila in filas:
            m, d = fila["metricas"], fila["derivadas"]
            inc_gap = fila["incremental_vs_c8gap"]
            inc_c2 = fila["incremental_vs_c2"]
            writer.writerow(
                [
                    fila["etiqueta"], fila["clase"], m["tp"], m["fp"],
                    m["fn"], m["tn"], round(d["precision"], 4),
                    round(d["recall"], 4), round(d["especificidad"], 4),
                    round(d["f1"], 4), round(d["f2"], 4),
                    fila["gate"]["pasa_ambos"],
                    fila["pareto"]["frontera"],
                    round(d["f1"] - referencia_c8gap_derivadas["f1"], 4),
                    round(d["f2"] - referencia_c8gap_derivadas["f2"], 4),
                    len(inc_gap["recuperados_tp"]),
                    len(inc_gap["perdidos_tp"]),
                    len(inc_gap["nuevos_fp"]),
                    len(inc_gap["fp_removidos"]),
                    len(inc_c2["recuperados_tp"]),
                    len(inc_c2["perdidos_tp"]),
                    len(inc_c2["nuevos_fp"]),
                ]
            )
    for fila in filas:
        print(_resumen_fila(fila))
    print(f"OK {len(filas)} configs en {duracion:.1f}s -> {SALIDA_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
