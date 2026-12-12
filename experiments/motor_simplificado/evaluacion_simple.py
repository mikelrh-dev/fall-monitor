"""Replay @15 del motor simple vs acumulativo dedup (secundario)."""

import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b",
          ROOT / "experiments/h6_alta_frecuencia", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
import entrega_v2.reglas.motor_sombra  # noqa: E402,F401
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
H6 = ROOT / "experiments/h6_alta_frecuencia"
SALIDA = HERE / "salidas_evaluacion_simple.json"
OBJETIVOS = ["le2i__Office_video_23", "mcfd__chute03_cam4", "mcfd__chute06_cam3",
             "mcfd__chute07_cam3", "mcfd__chute01_cam1", "gmdcsa24__Subject_1_Fall_07",
             "gmdcsa24__Subject_1_Fall_09", "le2i__Office_video_15",
             "gmdcsa24__Subject_1_ADL_04", "gmdcsa24__Subject_1_ADL_01"]


def main() -> int:
    inicio = time.perf_counter()
    labels = {}
    with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            labels[fila["event_id"]] = fila["label"]
    ids = list(labels)
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
    tp = fp = fn = episodios = 0
    por_id = {}
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = SimpleRuleEngine(settings=settings)
        n_eventos = 0
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            n_eventos += sum(1 for tr in upd.tracks if tr.fall.event is not None)
        predicted = n_eventos > 0
        label = labels[eid]
        por_id[eid] = {"predicted_any": predicted, "n_eventos_any": n_eventos}
        episodios += n_eventos
        if label == "fall" and predicted:
            tp += 1
        elif label == "fall":
            fn += 1
        elif label == "not_fallen" and predicted:
            fp += 1
    informe = {"metricas": {"TP": tp, "FP": fp, "FN": fn, "episodios": episodios},
               "objetivos": {o: por_id[o]["predicted_any"] for o in OBJETIVOS},
               "episodios_objetivos": {o: por_id[o]["n_eventos_any"] for o in OBJETIVOS},
               "segundos": round(time.perf_counter() - inicio, 1)}
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=1, ensure_ascii=False))
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
