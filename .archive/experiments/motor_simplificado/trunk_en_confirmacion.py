"""Angulos articulares en el primer registro CONFIRMED de cada episodio, por etiqueta."""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1].parent
EXP = ROOT / "experiments/motor_simplificado/expansion120"
ARCHIVOS = [EXP / "trazas_dev_774.jsonl", EXP / "trazas_dev_774b.jsonl",
            EXP / "trazas_fallvision_worker.jsonl"]
labels = {}
with (EXP / "seleccion80.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        if fila["split"] == "dev":
            labels[fila["local_name"].removesuffix(".mp4")] = fila["label"]

sesiones = defaultdict(list)
for ruta in ARCHIVOS:
    if not ruta.exists():
        continue
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        reg = json.loads(linea)
        if reg.get("kind") == "session_start":
            continue
        ses = re.sub(r"-vuelta-\d+$", "", reg["session"]).removeprefix("web-")
        sesiones[(ses, reg["track"])].append(reg)

filas = []
for (sesion, track), regs in sorted(sesiones.items()):
    regs.sort(key=lambda r: r["ts_ns"])
    prev = "NORMAL"
    for r in regs:
        if r["status"] == "CONFIRMED" and prev != "CONFIRMED":
            filas.append((labels.get(sesion, "?"), sesion, track, r["ts_ns"] / 1e9,
                          r.get("trunk_deg"), r.get("hip_deg"), r.get("knee_deg"),
                          r.get("thigh_deg"), r.get("raw"), r.get("est")))
        prev = r["status"]

for etiqueta in ("not_fallen", "fall"):
    sub = [f for f in filas if f[0] == etiqueta]
    trunks = sorted(f[4] for f in sub if f[4] is not None)
    print(f"\n{etiqueta}: n_episodios={len(sub)} trunk_deg min={trunks[:5]}")
    for f in sub:
        print(f"  t={f[3]:7.2f} trunk={f[4]} hip={f[5]} knee={f[6]} thigh={f[7]} "
              f"raw={f[8]} est={f[9]} {f[1][-50:]} trk{f[2]}")
