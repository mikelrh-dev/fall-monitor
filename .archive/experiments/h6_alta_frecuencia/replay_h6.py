"""H6.4 replay emparejado: C2 congelado (y shift20) sobre la maestra H6.

Condiciones primarias (simplificación del usuario): derivada 8 FPS vs máxima
disponible de la maestra (≤30 rejilla), misma fuente/conf/manifiesto.
Derivaciones por rejilla temporal causal sobre timestamps reales (sin
interpolar ni repetir); conf_min filtra detecciones por frame conservando
el frame (como inferencia directa a ese umbral, puente A).

Uso: python replay_h6.py --ids piloto|full --out sufijo [--workers 1]
Salida: salidas/replay_<sufijo>.json con filas por evento y confusiones.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

CACHE_ID = "0ce6e8d9346355031352fdbf496e7a4713a56f5e12d7d9d6987217cd43bb2254"
CACHE_DIR = HERE / "cache_maestra" / CACHE_ID / "train"
DERIVED_ID = "e2ac23d3e277491b40c36f07e8400f37a799e198aa212d5997953f34f041c0e6"
DERIVED_DIR = HERE / "cache_corregida" / DERIVED_ID / "train"
E66D_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
E66D_DIR = ROOT / "artifacts/prediction_cache" / E66D_ID / "train"

CONDICIONES = [
    # (nombre, fuente, fps_objetivo|None=nativa_maestra, conf_min)
    ("maestra30_c010", "maestra", None, 0.0),
    ("maestra8_c010", "maestra", 8.0, 0.0),
    ("maestra8_f025", "maestra", 8.0, 0.25),
    ("e66d_jpg_c025", "e66d", None, 0.0),
]


def derivar(frames, fps_objetivo):
    # Rejilla entera/racional (rejilla_h6): nunca flotante.
    from rejilla_h6 import seleccionar_registros
    return seleccionar_registros(frames, fps_objetivo)


def cargar(cache_dir, cache_id, ids):
    eventos = {}
    for ruta in cache_dir.rglob("*.jsonl"):
        if ruta.name.endswith(".partial") or ruta.stem not in ids:
            continue
        header, frames = _read_event_cache(ruta, cache_id=cache_id, split="train")
        eventos[str(header["event_id"])] = (header, frames)
    return eventos


def preparar(header, frames, fps_objetivo, conf_min):
    elegidos = derivar(frames, fps_objetivo)
    ts = [int(f["timestamp_ns"]) for f in elegidos]
    dets = [tuple(_detection_from_record(r) for r in (f.get("detections") or [])
                  if float(r["confidence"]) >= conf_min) for f in elegidos]
    return {"event_id": str(header["event_id"]), "label": str(header.get("label") or ""),
            "dataset": str(header.get("dataset") or "unknown"),
            "subject": str(header.get("subject") or ""), "group": str(header.get("group") or ""),
            "timestamps": ts, "detecciones": dets, "n_frames": len(elegidos)}


def confusion(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "n": len(filas)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", choices=("piloto", "full"), default="piloto")
    parser.add_argument("--out", default="piloto")
    parser.add_argument("--settings", choices=("c2", "shift20", "ambos"), default="c2")
    parser.add_argument("--cache", choices=("corregida", "maestra"), default="corregida")
    args = parser.parse_args()

    if args.ids == "piloto":
        with (HERE / "manifest_piloto48.csv").open(encoding="utf-8") as fh:
            ids = [fila["event_id"] for fila in csv.DictReader(fh)]
    else:
        with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
            ids = [fila["event_id"] for fila in csv.DictReader(fh)]

    settings = {"c2": ab.variantes()["aggr2_visor"]}
    if args.settings in ("shift20", "ambos"):
        settings["shift20"] = load_shadow_rule_settings(
            ROOT / "configs/candidata_s29_shift20_experimental.json")

    dir_maestra = DERIVED_DIR if args.cache == "corregida" else CACHE_DIR
    id_maestra = DERIVED_ID if args.cache == "corregida" else CACHE_ID
    fuentes = {
        "maestra": cargar(dir_maestra, id_maestra, set(ids)),
        "e66d": cargar(E66D_DIR, E66D_ID, set(ids)),
    }
    print(f"ids={len(ids)} maestra={len(fuentes['maestra'])} e66d={len(fuentes['e66d'])}", flush=True)
    faltan = [i for i in ids if i not in fuentes["maestra"]]
    if faltan:
        print(f"AVISO: {len(faltan)} ids sin payload maestra (full en curso?): {faltan[:5]}")

    salida = {"ids": args.ids, "cache_id_maestra": id_maestra, "cache_fuente": args.cache,
              "condiciones": {}, "filas": {}}
    inicio = time.perf_counter()
    for nombre_settings, st in settings.items():
        for nombre_cond, fuente, fps_obj, conf_min in CONDICIONES:
            filas = []
            for eid in ids:
                if eid not in fuentes[fuente]:
                    continue
                header, frames = fuentes[fuente][eid]
                evento = preparar(header, frames, fps_obj, conf_min)
                r = ab.reproducir(evento, st)
                filas.append({
                    "event_id": eid, "label": evento["label"], "dataset": evento["dataset"],
                    "subject": evento["subject"], "group": evento["group"],
                    "predicted_any": bool(r["predicted_any"]),
                    "n_eventos_any": r.get("n_eventos_any", 0),
                    "candidato_al_final": bool(r.get("candidato_al_final", False)),
                    "n_frames": evento["n_frames"], "condicion": nombre_cond,
                    "settings": nombre_settings})
            clave = f"{nombre_settings}|{nombre_cond}"
            salida["filas"][clave] = filas
            salida["condiciones"][clave] = confusion(filas)
            c = salida["condiciones"][clave]
            print(f"{clave}: TP{c['TP']} FP{c['FP']} FN{c['FN']} TN{c['TN']} n={c['n']} "
                  f"({time.perf_counter() - inicio:.0f}s)", flush=True)
    # Discordancias emparejadas vs maestra8_f025 (misma settings) y 30 vs 8 c010.
    for nombre_settings in settings:
        base8 = {f["event_id"]: f for f in salida["filas"].get(f"{nombre_settings}|maestra8_f025", [])}
        ocho010 = {f["event_id"]: f for f in salida["filas"].get(f"{nombre_settings}|maestra8_c010", [])}
        treinta = {f["event_id"]: f for f in salida["filas"].get(f"{nombre_settings}|maestra30_c010", [])}
        disc = []
        for eid in sorted(set(base8) & set(treinta)):
            if base8[eid]["predicted_any"] != treinta[eid]["predicted_any"]:
                disc.append({"event_id": eid, "label": treinta[eid]["label"],
                             "pred_maestra8_f025": base8[eid]["predicted_any"],
                             "pred_maestra30_c010": treinta[eid]["predicted_any"],
                             "pred_maestra8_c010": ocho010.get(eid, {}).get("predicted_any")})
        salida["condiciones"][f"{nombre_settings}|discordantes_30_vs_8f025"] = disc
        print(f"{nombre_settings} discordantes 30-vs-8f025: {len(disc)}")
    salida["segundos"] = round(time.perf_counter() - inicio, 1)
    destino = HERE / "salidas" / f"replay_{args.out}.json"
    destino.write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {destino} en {salida['segundos']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
