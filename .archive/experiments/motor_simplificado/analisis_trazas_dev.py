"""Cuantificacion por familias desde trazas completas dev (774c58e)."""

import csv
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/motor_simplificado/expansion120"
ARCHIVOS = [EXP / "trazas_dev_774.jsonl", EXP / "trazas_dev_774b.jsonl",
            EXP / "trazas_fallvision_worker.jsonl", EXP / "trazas_dev.jsonl"]

labels = {}
with (EXP / "seleccion80.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        if fila["split"] == "dev":
            labels[fila["local_name"].removesuffix(".mp4")] = fila["label"]

sesiones = {}
for ruta in ARCHIVOS:
    if not ruta.exists():
        continue
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        reg = json.loads(linea)
        if reg.get("kind") == "session_start":
            continue
        sesion = reg["session"].removeprefix("web-")
        sesion = re.sub(r"-vuelta-\d+$", "", sesion)
        s = sesiones.setdefault(sesion, {"eventos": [], "tracks": set(),
                                         "cand": set(), "conf": set(), "rearmes": 0,
                                         "boxes": {}})
        s["tracks"].add(reg["track"])
        if reg["status"] == "CANDIDATE":
            s["cand"].add(reg["track"])
        if reg["status"] == "CONFIRMED":
            s["conf"].add(reg["track"])
        if reg.get("reason") == "rearme_observado":
            s["rearmes"] += 1
        if reg.get("event"):
            s["eventos"].append((reg["ts_ns"] / 1e9, reg["track"]))
        s["boxes"].setdefault(reg["track"], []).append(reg["bbox"])

filas = []
for sesion, s in sorted(sesiones.items()):
    label = labels.get(sesion)
    if label is None:
        # buscar por contiene el stem
        m = [v for k, v in labels.items() if k.endswith(sesion) or sesion.endswith(k)]
        label = m[0] if m else "?"
    eventos = s["eventos"]
    # fuerza fantasma: tracks CANDIDATE jamas CONFIRMED con bbox casi fijo
    fantasmas = 0
    for tid in s["cand"] - s["conf"]:
        cajas = s["boxes"].get(tid, [])
        if len(cajas) >= 10:
            xs = [c[0] for c in cajas]
            ys = [c[1] for c in cajas]
            if max(xs) - min(xs) < 5 and max(ys) - min(ys) < 5:
                fantasmas += 1
    filas.append({
        "sesion": sesion, "label": label, "n_eventos": len(eventos),
        "primer_evento_s": round(eventos[0][0], 2) if eventos else None,
        "tracks": len(s["tracks"]), "fantasma_candidato": fantasmas,
        "rearmes": s["rearmes"],
    })

print(f"sesiones={len(filas)}")
for clave in ("fall", "not_fallen"):
    sub = [f for f in filas if f["label"] == clave]
    print(f"{clave}: n={len(sub)} con_evento={sum(1 for f in sub if f['n_eventos']>0)} "
          f"eventos_totales={sum(f['n_eventos'] for f in sub)} "
          f"prematuros<4s={sum(1 for f in sub if f['primer_evento_s'] is not None and f['primer_evento_s']<4)} "
          f"duplicados={sum(1 for f in sub if f['n_eventos']>1)}")
print("FP (not_fallen con evento):", [f["sesion"] for f in filas if f["label"] == "not_fallen" and f["n_eventos"] > 0])
print("FN (fall sin evento):", [f["sesion"] for f in filas if f["label"] == "fall" and f["n_eventos"] == 0])
print("duplicados:", [(f["sesion"], f["n_eventos"]) for f in filas if f["n_eventos"] > 1])
print("prematuros<4s:", [(f["sesion"], f["label"], f["primer_evento_s"]) for f in filas
                          if f["primer_evento_s"] is not None and f["primer_evento_s"] < 4])
print("rearmes>0:", [(f["sesion"], f["rearmes"]) for f in filas if f["rearmes"] > 0])
print("fantasma_candidato>0:", [(f["sesion"], f["fantasma_candidato"]) for f in filas if f["fantasma_candidato"] > 0])
print("tracks_max:", max((f["tracks"] for f in filas), default=0))
