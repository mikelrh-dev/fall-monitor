"""Secuencias de postura cruda/estabilizada entre confirmaciones (rearme->reconfirmacion)."""

import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/motor_simplificado/expansion120"
ARCHIVOS = [EXP / "trazas_dev_774.jsonl", EXP / "trazas_dev_774b.jsonl"]
OBJETIVOS = {"jinhui__view1": (2,), "chute18__cam3": (5, 10), "chute02__cam4": (1, 2),
             "chute07__cam7": (4,), "chute06__cam7": (1, 6)}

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
        ses = re.sub(r"-vuelta-\d+$", "", reg["session"])
        if any(k in ses for k in OBJETIVOS):
            sesiones[(ses, reg["track"])].append(reg)

for (ses, track), regs in sorted(sesiones.items()):
    clave = next(k for k in OBJETIVOS if k in ses)
    if track not in OBJETIVOS[clave]:
        continue
    regs.sort(key=lambda r: r["ts_ns"])
    print(f"\n=== {ses[-55:]} trk{track} n={len(regs)}")
    # rachas (raw,est,status) compactadas
    rachas = []
    for r in regs:
        key = (r.get("raw"), r.get("est"), r["status"])
        t = r["ts_ns"] / 1e9
        if rachas and rachas[-1][0] == key:
            rachas[-1][2] = t; rachas[-1][3] += 1
        else:
            rachas.append([key, t, t, 1])
    for key, t0, t1, n in rachas:
        if n >= 3 or key[2] in ("CONFIRMED", "CANDIDATE"):
            print(f"  {t0:6.2f}-{t1:6.2f} n={n:3d} raw={key[0]} est={key[1]} {key[2]}")
