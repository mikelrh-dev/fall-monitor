"""Replay @15 de variantes de activación por movimiento (transiciones).

Base equilibrado; variantes settings-only sobre fall:
- descent005/010/018: min_descent_ratio mayor (visor usa 0,01)
- paired: motion_activation_mode=paired_vertical (exige descenso Y velocidad)
- paired_d010: paired + min_descent_ratio=0,10
Reporta TP/FP/FN/episodios y veredicto en eventos objetivo.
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

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/evaluacion_transicion_h6.json"
OBJETIVOS = [
    "gmdcsa24__Subject_1_ADL_01",
    "gmdcsa24__Subject_1_ADL_04",
    "gmdcsa24__Subject_1_Fall_07",
    "fallvision__f_raw_b_1__B_D_0002",
    "fallvision__f_raw_b_1__B_D_0001",
]


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn,
            "episodios": sum(f.get("n_eventos_any", 0) for f in filas)}


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, None, 0.0))
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    base = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))
    variantes = {
        "eq_base": base,
        "descent005": replace(base, fall=replace(base.fall, min_descent_ratio=0.05)),
        "descent010": replace(base, fall=replace(base.fall, min_descent_ratio=0.10)),
        "descent018": replace(base, fall=replace(base.fall, min_descent_ratio=0.18)),
        "paired": replace(base, fall=replace(
            base.fall, motion_activation_mode="paired_vertical")),
        "paired_d010": replace(base, fall=replace(
            base.fall, motion_activation_mode="paired_vertical",
            min_descent_ratio=0.10)),
    }
    informe = {}
    for nombre, settings in variantes.items():
        filas = []
        for evento in eventos:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"]),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        por_id = {f["event_id"]: f["predicted_any"] for f in filas}
        informe[nombre] = {"metricas": metricas(filas),
                           "objetivos": {o.split("__")[-1]: por_id.get(o) for o in OBJETIVOS}}
        print(f"{nombre}: {informe[nombre]} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
