"""S29/F2: bounded combinations of the three OFAT gate-pass fields.

Combines, over the c8gap base, the fields that passed G1+G2 alone in
F1 (posture.lying_trunk_min_deg=20, tracking.max_center_shift=2.0,
tracking.multi_track_min_hits=1): pairs and the triple (4 combos max,
pre-plan budget). Anchors C2/c8/c8gap are replayed in the same run and
must reproduce their frozen counts or the run aborts without writing.
Gates are computed vs C2; incrementals vs C2, c8 and c8gap.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s29/combinaciones_s29.py --workers 4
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
from experiments.s27.variantes_s27 import (  # noqa: E402
    _fusionar,
    _metricas_derivadas,
)

SALIDA_JSON = ROOT / "experiments" / "s29" / "salidas" / "combinaciones_s29.json"
SALIDA_CSV = ROOT / "experiments" / "s29" / "salidas" / "combinaciones_s29.csv"

_C8: dict[str, Any] = {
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
_C8GAP = _fusionar(_C8, {"fall": {"max_gap_ns": 750_000_000}})
_TRUNK20 = {"posture": {"lying_trunk_min_deg": 20}}
_SHIFT20 = {"tracking": {"max_center_shift": 2.0}}
_HITS1 = {"tracking": {"multi_track_min_hits": 1}}

COMBOS: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("combo_trunk_shift", _fusionar(_C8GAP, _TRUNK20, _SHIFT20)),
    ("combo_trunk_hits", _fusionar(_C8GAP, _TRUNK20, _HITS1)),
    ("combo_shift_hits", _fusionar(_C8GAP, _SHIFT20, _HITS1)),
    ("combo_triple", _fusionar(_C8GAP, _TRUNK20, _SHIFT20, _HITS1)),
)

ETIQUETAS_ESPERADAS: tuple[str, ...] = (
    "ancla_c2",
    "ref_c8",
    "ref_c8gap",
) + tuple(etiqueta for etiqueta, _ in COMBOS)

_ESPERADOS = (
    {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18},
    {"tp": 357, "fp": 52, "fn": 36, "tn": 207, "mixed": 18},
    {"tp": 359, "fp": 52, "fn": 34, "tn": 207, "mixed": 18},
)


def generar_configuraciones() -> list[dict[str, Any]]:
    configuraciones = [_config_desde_overlay(0, {})]
    configuraciones[0]["etiqueta"] = "ancla_c2"
    for etiqueta, overlay in (
        ("ref_c8", _C8),
        ("ref_c8gap", _C8GAP),
    ):
        configuracion = _config_desde_overlay(
            len(configuraciones), dict(overlay)
        )
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    for etiqueta, overlay in COMBOS:
        configuracion = _config_desde_overlay(
            len(configuraciones), dict(overlay)
        )
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    return configuraciones


def _coincide(metricas: Mapping[str, Any] | None, esperado: Mapping[str, int]) -> bool:
    return metricas is not None and all(
        metricas.get(clave) == valor for clave, valor in esperado.items()
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S29/F2: combinaciones acotadas de los campos OFAT que "
            "superaron G1+G2, sobre la base c8gap."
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
        anclas = [futuros[i].result() for i in range(3)]
        if not verificar_ancla(anclas[0].get("metricas")) or not all(
            _coincide(anclas[i].get("metricas"), _ESPERADOS[i]) for i in (1, 2)
        ):
            for futuro in futuros[3:]:
                futuro.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(
                "ERROR: alguna ancla (C2/c8/c8gap) no reproduce lo esperado; "
                f"observado {[a.get('metricas') for a in anclas]}. "
                "Abortada sin salidas.",
                file=sys.stderr,
            )
            return 1
        resultados = anclas + [futuro.result() for futuro in futuros[3:]]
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

    def _preds(resultado: Mapping[str, Any]) -> list[bool]:
        return [bool(resultado["predicciones_evento"][e]) for e in event_ids]

    referencias = {
        "c2": _preds(resultados[0]),
        "c8": _preds(resultados[1]),
        "c8gap": _preds(resultados[2]),
    }
    derivadas = {
        r["config_id"]: _metricas_derivadas(r["metricas"]) for r in resultados
    }
    dominancia = clasificar_dominancia(
        {
            cid: {"recall": d["recall"], "precision": d["precision"]}
            for cid, d in derivadas.items()
        }
    )

    filas: list[dict[str, Any]] = []
    for config, resultado in zip(configuraciones, resultados):
        metricas = resultado["metricas"]
        pred = _preds(resultado)
        gate_g1 = evaluar_puerta(
            "G1_grupo_cabecera", metricas, grupos_g1, y_true, pred, referencias["c2"], indices
        )
        gate_g2 = evaluar_puerta(
            "G2_actor_estricto", metricas, claves_g2, y_true, pred, referencias["c2"], indices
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
                    etiquetas, referencias["c2"], pred, event_ids
                ),
                "incremental_vs_c8": eventos_incrementales(
                    etiquetas, referencias["c8"], pred, event_ids
                ),
                "incremental_vs_c8gap": eventos_incrementales(
                    etiquetas, referencias["c8gap"], pred, event_ids
                ),
                "gate": {"g1": gate_g1, "g2": gate_g2, "pasa_ambos": pasa},
                "pareto": dominancia[resultado["config_id"]],
                "clase": clasificar_configuracion(pasa, dominada),
                "predicciones_evento": pred,
                "duracion_s": resultado.get("duracion_s"),
            }
        )

    payload = {
        "metadata": {
            "descripcion": (
                "S29/F2: combinaciones acotadas (<=4) de los campos OFAT "
                "que superaron G1+G2 en F1, sobre la base c8gap; anclas "
                "C2/c8/c8gap en la misma corrida; puerta S25 vs C2. Sin "
                "cambios en src/. In-sample (train): no es validacion "
                "independiente del YOLO."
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
                "recuperados_vs_c2", "perdidos_vs_c2", "nuevos_fp_vs_c2",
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
        inc = fila["incremental_vs_c8gap"]
        print(
            f"{fila['etiqueta']:22s} {fila['clase']:11s} "
            f"TP{m['tp']:3d} FP{m['fp']:3d} FN{m['fn']:3d} TN{m['tn']:3d} "
            f"P{d['precision']:.4f} R{d['recall']:.4f} F1{d['f1']:.4f} "
            f"F2{d['f2']:.4f} gate={fila['gate']['pasa_ambos']} "
            f"vsC8gap +{len(inc['recuperados_tp'])}/-{len(inc['perdidos_tp'])}"
            f"/fp+{len(inc['nuevos_fp'])}"
        )
    print(f"OK {len(filas)} configs en {duracion:.1f}s -> {SALIDA_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
