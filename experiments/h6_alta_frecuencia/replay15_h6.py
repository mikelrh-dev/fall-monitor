"""H6 (paralela): replay a 15 FPS por submuestreo entero de la corregida.

Condiciones exactas pedidas: C2, C2+ratio recumbent 0,6 y shift20+grouping,
a 15 FPS nominales (rejilla entera causal sobre timestamps) y conf de
extracción 0,10. Sin barridos ni inferencia nueva. Métricas TP/FP/recall/
precisión/F1, episodios, alertas del conjunto fijo (217) y predicción en los
4 casos RED cotidianos. Salida: salidas/replay15_h6.json.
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
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

SALIDA = HERE / "salidas/replay15_h6.json"
RED_IDS = [
    "fallvision__nf_raw_b_1__B_N_121_resized",
    "fallvision__nf_raw_b_1__B_N_141_resized",
    "gmdcsa24__Subject_1_ADL_04",
    "fallvision__nf_raw_c_1__C_D_0025",
]


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "recall": round(rec, 4),
            "precision": round(prec, 4), "F1": round(f1, 4),
            "episodios": sum(f.get("n_eventos_any", 0) for f in filas)}


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    base_c2 = ab.variantes()["aggr2_visor"]
    base_shift = load_shadow_rule_settings(
        ROOT / "configs/candidata_s29_shift20_experimental.json")
    variantes = {
        "c2_15c010": base_c2,
        "c2_ratio06_15c010": replace(base_c2, fall=replace(
            base_c2.fall, recumbent_min_descent_ratio=0.6)),
        "shift20_grouping_15c010": replace(base_shift, tracking=replace(
            base_shift.tracking, duplicate_grouping_enabled=True)),
    }
    from experiments.s25_motor import permanencia_o6
    conjunto, _h = permanencia_o6._cargar_conjunto_fijo()
    conjunto = set(conjunto)

    salida = {"fps_objetivo": 15.0, "variantes": {}}
    eventos_prep = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos_prep.append(rh.preparar(header, frames, 15.0, 0.0))
    for nombre, settings in variantes.items():
        filas = []
        for evento in eventos_prep:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "dataset": evento["dataset"],
                          "predicted_any": bool(r["predicted_any"]),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        por_id = {f["event_id"]: f for f in filas}
        m = metricas(filas)
        m["alertas_conjunto_fijo_217"] = sum(
            1 for eid in conjunto if por_id.get(eid, {}).get("predicted_any"))
        m["RED_cotidianas"] = {rid: bool(por_id[rid]["predicted_any"]) for rid in RED_IDS}
        salida["variantes"][nombre] = {"metricas": m, "filas": filas}
        print(f"{nombre}: {m} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    salida["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
