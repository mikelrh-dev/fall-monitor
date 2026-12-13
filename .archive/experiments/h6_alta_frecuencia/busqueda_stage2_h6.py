"""Etapa 2 multivariable PREPARADA (no ejecutar con GRU en curso).

Justificación por discordancias observadas (stage1 + overlays + replay15):
- S2-A ratio0.3@62.5ms + grouping @15: grouping es ortogonal (tracks
  duplicados) y a @max recortó FP-2/episodios sin perder TP; su interacción
  con el umbral recumbent no se ha medido.
- S2-B ratio0.3@62.5ms sobre base shift20 @15: shift20+grouping@15 tuvo el
  mejor F1 (0,9065) pero FP63; ratio0.3 recorta activaciones recumbent
  débiles (todas las pérdidas stage1 fueron recumbent ratio 0,10-0,29).
- S2-C ratio0.6@125ms + grouping @15: config más P0 de stage1 (347/38);
  grouping podría mejorar episodios sin tocar la activación.
- S2-D celdas declaradas faltantes (no búsqueda): c2_ratio06@8_c010 y
  shift20_grouping@8_c010, para cerrar las tripletas de frecuencia.
Selección: mismo LOFO G1 de stage1 solo en @15 para S2-A..C; S2-D se reporta
tal cual. Ejecutar SOLO con --confirmado y sin GRU en curso (CPU worker libre):
    python busqueda_stage2_h6.py --confirmado
"""

import argparse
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

SALIDA = HERE / "salidas/busqueda_stage2_h6.json"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "F1": round(f1, 4)}


def con_ratio_lying(settings, ratio, lying_ms):
    return replace(settings, fall=replace(
        settings.fall, recumbent_min_descent_ratio=ratio,
        lying_confirmation_ns=int(lying_ms * 1_000_000)))


def con_grouping(settings):
    return replace(settings, tracking=replace(
        settings.tracking, duplicate_grouping_enabled=True))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmado", action="store_true",
                        help="obligatorio: replays CPU; no lanzar con GRU en curso")
    args = parser.parse_args()
    if not args.confirmado:
        print("PREPARADO, no ejecutado: falta --confirmado (no lanzar con GRU en curso).")
        return 0
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    folds = {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            folds[fila["event_id"]] = int(fila["fold_g1"])
    base_c2 = ab.variantes()["aggr2_visor"]
    base_shift = load_shadow_rule_settings(
        ROOT / "configs/candidata_s29_shift20_experimental.json")
    plan = [
        ("S2A_ratio03_grouping_15", con_grouping(con_ratio_lying(base_c2, 0.3, 62.5)), 15.0, "cache15"),
        ("S2B_shift20_ratio03_15", con_ratio_lying(base_shift, 0.3, 62.5), 15.0, "cache15"),
        ("S2C_ratio06_125_grouping_15", con_grouping(con_ratio_lying(base_c2, 0.6, 125.0)), 15.0, "cache15"),
        ("S2D_ratio06_8", con_ratio_lying(base_c2, 0.6, 62.5), 8.0, "corregida"),
        ("S2D_shift20grouping_8", con_grouping(base_shift), 8.0, "corregida"),
    ]
    caches = {
        "cache15": rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids)),
        "corregida": rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids)),
    }
    informe = {"plan": {}}
    for nombre, settings, fps_obj, cual in plan:
        filas = []
        for eid in ids:
            header, frames = caches[cual][eid]
            evento = rh.preparar(header, frames, fps_obj if cual == "corregida" else None, 0.0)
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": eid, "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"]),
                          "fold_g1": folds.get(eid, -1),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        binarias = [f for f in filas if f["label"] in ("fall", "not_fallen")]
        informe["plan"][nombre] = {"metricas": metricas(binarias), "filas": filas}
        print(f"{nombre}: {metricas(binarias)} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
