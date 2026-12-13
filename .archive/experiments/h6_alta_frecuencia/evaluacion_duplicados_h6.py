"""Replay @15: acumulativo d005 vs +agrupacion duplicados vs +recovery 2s.

Mide TP/FP/FN/episodios y episodios en chute01_cam1 (duplicados en vivo).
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
SALIDA = HERE / "salidas/evaluacion_duplicados_h6.json"
OBJETIVOS = ["mcfd__chute01_cam1", "gmdcsa24__Subject_1_Fall_07",
             "gmdcsa24__Subject_1_ADL_01", "gmdcsa24__Subject_1_ADL_04"]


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
    base = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_experimental.json")
    variantes = {
        "d005_base": base,
        "d005+grouping": replace(base, tracking=replace(
            base.tracking, duplicate_grouping_enabled=True)),
        "d005+recovery2s": replace(base, fall=replace(
            base.fall, recovery_ns=2_000_000_000)),
        "d005+grouping+recovery2s": replace(base, fall=replace(
            base.fall, recovery_ns=2_000_000_000), tracking=replace(
            base.tracking, duplicate_grouping_enabled=True)),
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
        informe[nombre] = {
            "metricas": metricas(filas),
            "chute01_episodios": por_id["mcfd__chute01_cam1"]["n_eventos_any"],
            "objetivos": {o: por_id[o]["predicted_any"] for o in OBJETIVOS},
        }
        print(f"{nombre}: {informe[nombre]} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
