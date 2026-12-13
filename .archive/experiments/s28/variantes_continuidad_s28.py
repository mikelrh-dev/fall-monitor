"""S28/F1a: same-ID continuity overlay replay (gated on F0 taxonomy).

Evaluates bounded extensions of the two same-ID gap mechanisms over the
current visor (C2): detector hueco temporal (`fall.max_gap_ns`, absent
from the visor config so the 350 ms dataclass default applies) and
tracker retention (`tracking.max_gap_ns`, 750 ms in the visor). No src/
changes: everything is a validated overlay over `configs/visor_prueba.json`
via the S25 barrido machinery. References in the same run: C2 anchor
(overlay {}) and the c8 experimental candidate; gates are computed vs C2
(S25 gate) and incrementals are reported vs both C2 and c8. The C2 anchor
must reproduce TP352/FP47/FN41/TN212 and the c8 reference TP357/FP52/FN36/
TN207 exactly, or the run aborts without writing outputs.

Run from repo root (CPU only, <=4 workers, BLAS pinned):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s28/variantes_continuidad_s28.py --workers 4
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

SALIDA_JSON = (
    ROOT / "experiments" / "s28" / "salidas" / "variantes_continuidad_s28.json"
)
SALIDA_CSV = (
    ROOT / "experiments" / "s28" / "salidas" / "variantes_continuidad_s28.csv"
)

C8_ESPERADA = {"tp": 357, "fp": 52, "fn": 36, "tn": 207, "mixed": 18}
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

VARIANTES: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("f1_gap_fall750", {"fall": {"max_gap_ns": 750_000_000}}),
    ("f1_gap_fall1250", {"fall": {"max_gap_ns": 1_250_000_000}}),
    ("f1_gap_track1250", {"tracking": {"max_gap_ns": 1_250_000_000}}),
    ("f1_gap_track2500", {"tracking": {"max_gap_ns": 2_500_000_000}}),
    ("f1_gap_fall750_track1250", {
        "fall": {"max_gap_ns": 750_000_000},
        "tracking": {"max_gap_ns": 1_250_000_000},
    }),
    ("f1_gap_fall1250_track2500", {
        "fall": {"max_gap_ns": 1_250_000_000},
        "tracking": {"max_gap_ns": 2_500_000_000},
    }),
)

ETIQUETAS_ESPERADAS: tuple[str, ...] = ("ancla_c2", "ref_c8") + tuple(
    etiqueta for etiqueta, _ in VARIANTES
)

VARIANTES_C8: tuple[tuple[str, Mapping[str, Any]], ...] = tuple(
    (f"c8_{etiqueta[3:]}", _fusionar(_C8_OVERLAY, overlay))
    for etiqueta, overlay in VARIANTES
    if etiqueta
    in (
        "f1_gap_fall750",
        "f1_gap_fall1250",
        "f1_gap_track1250",
        "f1_gap_fall750_track1250",
        "f1_gap_fall1250_track2500",
    )
)

ETIQUETAS_C8: tuple[str, ...] = ("ancla_c2", "ref_c8") + tuple(
    etiqueta for etiqueta, _ in VARIANTES_C8
)


def generar_configuraciones() -> list[dict[str, Any]]:
    """C2 anchor, c8 reference, then the bounded F1a gap overlays."""
    configuraciones = [_config_desde_overlay(0, {})]
    configuraciones[0]["etiqueta"] = "ancla_c2"
    referencia = _config_desde_overlay(1, dict(_C8_OVERLAY))
    referencia["etiqueta"] = "ref_c8"
    configuraciones.append(referencia)
    for etiqueta, overlay in VARIANTES:
        configuracion = _config_desde_overlay(
            len(configuraciones), dict(overlay)
        )
        configuracion["etiqueta"] = etiqueta
        configuraciones.append(configuracion)
    return configuraciones


def generar_configuraciones_c8() -> list[dict[str, Any]]:
    """C2 anchor, c8 reference, then c8 + same-ID gap overlays."""
    configuraciones = [_config_desde_overlay(0, {})]
    configuraciones[0]["etiqueta"] = "ancla_c2"
    referencia = _config_desde_overlay(1, dict(_C8_OVERLAY))
    referencia["etiqueta"] = "ref_c8"
    configuraciones.append(referencia)
    for etiqueta, overlay in VARIANTES_C8:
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
            "S28/F1a: overlays de hueco mismo-ID (fall/tracking max_gap) "
            "sobre C2, con referencias C2 y c8 en la misma corrida."
        )
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conjunto", choices=("base", "c8"), default="base")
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

    if args.conjunto == "c8":
        configuraciones = generar_configuraciones_c8()
        SALIDA_JSON = (
            ROOT
            / "experiments"
            / "s28"
            / "salidas"
            / "variantes_continuidad_c8_s28.json"
        )
        SALIDA_CSV = (
            ROOT
            / "experiments"
            / "s28"
            / "salidas"
            / "variantes_continuidad_c8_s28.csv"
        )
    else:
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
        resultado_ancla = futuros[0].result()
        resultado_c8 = futuros[1].result()
        if not verificar_ancla(resultado_ancla.get("metricas")) or not _coincide(
            resultado_c8.get("metricas"), C8_ESPERADA
        ):
            for futuro in futuros[2:]:
                futuro.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(
                "ERROR: ancla C2 o referencia c8 no reproducen lo esperado; "
                f"observado ancla={resultado_ancla.get('metricas')} "
                f"c8={resultado_c8.get('metricas')}. Abortada sin salidas.",
                file=sys.stderr,
            )
            return 1
        resultados = [resultado_ancla, resultado_c8] + [
            futuro.result() for futuro in futuros[2:]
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

    def _preds(resultado: Mapping[str, Any]) -> list[bool]:
        return [bool(resultado["predicciones_evento"][e]) for e in event_ids]

    referencia_c2 = _preds(resultados[0])
    referencia_c8 = _preds(resultados[1])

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
            "G1_grupo_cabecera", metricas, grupos_g1, y_true, pred, referencia_c2, indices
        )
        gate_g2 = evaluar_puerta(
            "G2_actor_estricto", metricas, claves_g2, y_true, pred, referencia_c2, indices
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
                    etiquetas, referencia_c2, pred, event_ids
                ),
                "incremental_vs_c8": eventos_incrementales(
                    etiquetas, referencia_c8, pred, event_ids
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
                "S28/F1a: extension acotada de huecos mismo-ID por overlays "
                "(fall.max_gap_ns / tracking.max_gap_ns) sobre el visor C2, "
                "con referencias C2 y c8; puerta S25 vs C2. Sin cambios en "
                "src/. La validacion agrupada no es validacion independiente "
                "del YOLO (train in-sample)."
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
        inc = fila["incremental_vs_c2"]
        print(
            f"{fila['etiqueta']:28s} {fila['clase']:11s} "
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
