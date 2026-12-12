"""Analisis de la traza de cierre diagnostico 774c58e (trazas_cierre_diag774.jsonl)."""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/motor_simplificado/expansion120"
ruta = Path(sys.argv[1]) if len(sys.argv) > 1 else EXP / "trazas_cierre_diag774.jsonl"
sesiones = defaultdict(lambda: {"eventos": [], "tracks": set(), "rearmes": 0, "t_max": 0.0, "n": 0})
for linea in ruta.read_text(encoding="utf-8").splitlines():
    if not linea.strip():
        continue
    reg = json.loads(linea)
    if reg.get("kind") == "session_start":
        continue
    ses = reg["session"]  # conserva -vuelta-N para separar pasadas
    s = sesiones[ses]
    s["n"] += 1
    s["tracks"].add(reg["track"])
    s["t_max"] = max(s["t_max"], reg["ts_ns"] / 1e9)
    if reg.get("event"):
        s["eventos"].append((round(reg["ts_ns"] / 1e9, 2), reg["track"]))
    if reg.get("reason") == "rearme_observado":
        s["rearmes"] += 1

for ses in sorted(sesiones):
    s = sesiones[ses]
    print(f"{ses} t_max={s['t_max']:.1f} n={s['n']} tracks={sorted(s['tracks'])} "
          f"eventos={len(s['eventos'])} rearmes={s['rearmes']}")
    for ev in s["eventos"]:
        print(f"    evento t={ev[0]} trk{ev[1]}")
