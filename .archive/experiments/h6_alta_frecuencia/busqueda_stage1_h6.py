"""Búsqueda multivariable acotada (etapa 1) sobre C2 a 15 FPS, sin barridos.

Espacio justificado (regiones prometedoras previas, sin repetir OFAT S29):
recumbent_min_descent_ratio ∈ {0,1 0,3 0,6} × lying_confirmation_ms
∈ {62,5 125 250} sobre base C2, a 15 FPS (submuestreo entero, conf0,10).
Selección SOLO en folds internos agrupados G1: procedimiento LOFO
(leave-one-fold-out): en cada fold retenido se elige la config de mejor F1
en los otros 4 (desempate: menos FP) y se evalúa en el retenido; el agregado
OOF de selección se compara con configs fijas. Sin selección sobre el fold
evaluado. Optuna no está instalado y no se instala: búsqueda manual por etapas.
"""

import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402

SALIDA = HERE / "salidas/busqueda_stage1_h6.json"


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "F1": round(f1, 4)}


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    folds = {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            folds[fila["event_id"]] = int(fila["fold_g1"])
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, 15.0, 0.0))
    from experiments.s25_motor import permanencia_o6
    conjunto, _h = permanencia_o6._cargar_conjunto_fijo()
    conjunto = set(conjunto)

    base = ab.variantes()["aggr2_visor"]
    configs = {}
    for ratio in (0.1, 0.3, 0.6):
        for lying_ms in (62.5, 125.0, 250.0):
            nombre = f"ratio{ratio}_lying{lying_ms:g}ms"
            configs[nombre] = replace(base, fall=replace(
                base.fall, recumbent_min_descent_ratio=ratio,
                lying_confirmation_ns=int(lying_ms * 1_000_000)))

    por_config = {}
    for nombre, settings in configs.items():
        filas = []
        for evento in eventos:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"]),
                          "fold_g1": folds.get(evento["event_id"], -1)})
        por_config[nombre] = filas
        binarias = [f for f in filas if f["label"] in ("fall", "not_fallen")]
        print(f"{nombre}: {metricas(binarias)} fijo217={sum(1 for f in filas if f['event_id'] in conjunto and f['predicted_any'])} "
              f"({time.perf_counter() - inicio:.0f}s)", flush=True)

    # Selección LOFO por fold retenido G1.
    oof = []
    elecciones = {}
    for k in range(5):
        mejor, mejor_clave = None, None
        for nombre, filas in por_config.items():
            sel = [f for f in filas if f["fold_g1"] != k and f["label"] in ("fall", "not_fallen")]
            m = metricas(sel)
            clave = (m["F1"], -m["FP"], m["TP"])
            if mejor_clave is None or clave > mejor_clave:
                mejor, mejor_clave = nombre, clave
        elecciones[f"fold{k}"] = mejor
        retenidas = [f for f in por_config[mejor]
                     if f["fold_g1"] == k and f["label"] in ("fall", "not_fallen")]
        oof.extend(retenidas)
        print(f"fold{k}: elige {mejor} -> retenido {metricas(retenidas)}", flush=True)
    informe = {
        "configs": {n: {"pooled_binario": metricas(
            [f for f in filas if f["label"] in ("fall", "not_fallen")]),
            "fijo217": sum(1 for f in filas if f["event_id"] in conjunto and f["predicted_any"])}
            for n, filas in por_config.items()},
        "seleccion_LOFO": {"elecciones": elecciones, "OOF_agregado": metricas(oof)},
        "filas_por_config": por_config,
        "segundos": round(time.perf_counter() - inicio, 1),
    }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print("OOF seleccion LOFO:", informe["seleccion_LOFO"])
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
