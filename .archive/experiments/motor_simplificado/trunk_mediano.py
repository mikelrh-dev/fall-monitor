"""Mediana de trunk_deg en [confirmacion-0.5s, +1s] por episodio confirmado."""

import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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
            t0 = r["ts_ns"] / 1e9
            vals = [x["trunk_deg"] for x in regs
                    if x.get("trunk_deg") is not None
                    and t0 - 0.5 <= x["ts_ns"] / 1e9 <= t0 + 1.0]
            med = statistics.median(vals) if vals else None
            filas.append((labels.get(sesion, "?"), med, sesion, track, t0))
        prev = r["status"]

for etiqueta in ("not_fallen", "fall"):
    sub = sorted([f for f in filas if f[0] == etiqueta and f[1] is not None], key=lambda f: f[1])
    print(f"\n{etiqueta}: n={len(sub)}")
    for f in sub[:8]:
        print(f"  med={f[1]:.1f} t={f[4]:.2f} {f[2][-48:]} trk{f[3]}")
    if etiqueta == "fall" and sub:
        print(f"  ... max={sub[-1][1]:.1f}")
