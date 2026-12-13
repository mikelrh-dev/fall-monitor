"""Replay @15: acumulativo dedup vs +detector con postura estabilizada (S1)."""

import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b",
          ROOT / "experiments/h6_alta_frecuencia", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
import entrega_v2.reglas.motor_sombra  # noqa: E402,F401  (precarga worktree antes que ablacion via junction)
import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
H6 = ROOT / "experiments/h6_alta_frecuencia"
SALIDA = HERE / "salidas_evaluacion_s1.json"
OBJETIVOS = ["le2i__Office_video_23", "mcfd__chute03_cam4", "mcfd__chute06_cam3",
             "mcfd__chute07_cam3", "mcfd__chute01_cam1", "gmdcsa24__Subject_1_Fall_07",
             "gmdcsa24__Subject_1_Fall_09", "le2i__Office_video_15",
             "gmdcsa24__Subject_1_ADL_04", "gmdcsa24__Subject_1_ADL_01"]


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn,
            "episodios": sum(f.get("n_eventos_any", 0) for f in filas)}


def main() -> int:
    HERE.mkdir(parents=True, exist_ok=True)
    inicio = time.perf_counter()
    with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, None, 0.0))
    base = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json")
    variantes = {
        "dedup": base,
        "dedup+stabfeed": replace(base, tracking=replace(
            base.tracking, detector_use_stabilized_posture=True)),
    }
    informe = {}
    for nombre, settings in variantes.items():
        filas = []
        for evento in eventos:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"]),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        por_id = {f["event_id"]: f for f in filas}
        informe[nombre] = {"metricas": metricas(filas),
                           "objetivos": {o: por_id[o]["predicted_any"] for o in OBJETIVOS},
                           "episodios_objetivos": {o: por_id[o]["n_eventos_any"] for o in OBJETIVOS}}
        print(f"{nombre}: {informe[nombre]} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
