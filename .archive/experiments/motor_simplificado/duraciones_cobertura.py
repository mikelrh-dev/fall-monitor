"""Duraciones (metadata cv2) y cobertura de traza de los pendientes dev largos."""

import csv
import json
import re
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/motor_simplificado/expansion120"
OBJETIVOS = [
    "edf__jinhui__view1__rgb__jinhui_view1_rgb.mp4",
    "edf__jinhui__view2__rgb__jinhui_view2_rgb.mp4",
    "edf__songsong__view1__rgb__songsong_view1_rgb.mp4",
    "edf__songsong__view2__rgb__songsong_view2_rgb.mp4",
    "edf__zhong__view1__rgb__zhong_view1_rgb.mp4",
    "mcfd__chute22__cam3.mp4",
    "le2i__Office__video_8.mp4",
]
TRAZAS = ["trazas_dev_774.jsonl", "trazas_dev_774b.jsonl",
          "trazas_fallvision_worker.jsonl", "trazas_dev.jsonl"]

cobertura = {}
for nombre in OBJETIVOS:
    sesion = "web-" + nombre.removesuffix(".mp4")
    cobertura[sesion] = {"t_max": 0.0, "eventos": 0, "tracks": set(), "rearmes": 0}
for fichero in TRAZAS:
    ruta = EXP / fichero
    if not ruta.exists():
        continue
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        reg = json.loads(linea)
        sesion = re.sub(r"-vuelta-\d+$", "", reg.get("session", ""))
        if sesion not in cobertura or reg.get("kind") == "session_start":
            continue
        c = cobertura[sesion]
        c["t_max"] = max(c["t_max"], reg["ts_ns"] / 1e9)
        c["tracks"].add(reg["track"])
        if reg.get("event"):
            c["eventos"] += 1
        if reg.get("reason") == "rearme_observado":
            c["rearmes"] += 1

labels = {}
with (EXP / "seleccion80.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        labels[fila["local_name"]] = (fila["label"], fila["split"])

for nombre in OBJETIVOS:
    ruta = EXP / "videos" / nombre
    cap = cv2.VideoCapture(str(ruta))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    dur = frames / fps if fps else 0.0
    c = cobertura["web-" + nombre.removesuffix(".mp4")]
    print(f"{nombre} label={labels.get(nombre)} dur_s={dur:.1f} "
          f"trace_max_s={c['t_max']:.1f} cobertura={100*c['t_max']/dur if dur else 0:.0f}% "
          f"eventos={c['eventos']} tracks={len(c['tracks'])} rearmes={c['rearmes']}")
