"""Activaciones/cancelaciones y LYING sostenido sin episodio, por sesion dev.

Fuente de verdad: trazas completas (*_774*.jsonl + fallvision_worker).
Salida acotada: claves de un registro, transiciones clave por sesion objetivo
y conteos agregados por etiqueta/fuente.
"""

import csv
import json
import re
from collections import Counter, defaultdict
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

def clave_sesion(reg):
    s = re.sub(r"-vuelta-\d+$", "", reg["session"]).removeprefix("web-")
    return s

sesiones = defaultdict(list)
for ruta in ARCHIVOS:
    if not ruta.exists():
        continue
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    if ruta == ARCHIVOS[0] and lineas:
        print("CLAVES:", sorted(json.loads(lineas[1]).keys()))
    for linea in lineas:
        if not linea.strip():
            continue
        reg = json.loads(linea)
        if reg.get("kind") == "session_start":
            continue
        sesiones[(clave_sesion(reg), reg["track"])].append(reg)

OBJETIVOS = [
    "le2i__Office__video_8", "le2i__Office__video_13",
    "GMDCSA24__Subject_1__ADL__06", "fallvision__train__nf_raw_b_1__B_N_121_resized",
]
for (sesion, track), regs in sorted(sesiones.items()):
    if not any(sesion.endswith(o) or o.endswith(sesion) for o in OBJETIVOS):
        continue
    regs.sort(key=lambda r: r["ts_ns"])
    print(f"\n=== {sesion} track={track} label={labels.get(sesion)} n={len(regs)}")
    prev_status = None
    for r in regs:
        st = r["status"]
        if st != prev_status and (st in ("CANDIDATE", "CONFIRMED") or prev_status == "CANDIDATE"):
            extra = {k: r.get(k) for k in ("reason", "event") if k in r}
            print(f"  t={r['ts_ns']/1e9:6.2f} {prev_status}->{st} {extra}")
        prev_status = st
    # LYING sostenido (raw+est) estando NORMAL: max racha
    racha = 0; mejor = 0; t_inicio = None; mejor_inicio = None
    prev_t = None
    for r in regs:
        t = r["ts_ns"] / 1e9
        acuerdo = r.get("raw") == "LYING" and r.get("est") == "LYING" and r["status"] == "NORMAL"
        if acuerdo:
            if racha == 0:
                t_inicio = t
            racha += 1
            if racha > mejor:
                mejor = racha; mejor_inicio = t_inicio
        else:
            racha = 0
        prev_t = t
    print(f"  LYING_NORMAL racha_max_obs={mejor} desde={mejor_inicio}")

# Agregado: sesiones con LYING sostenido en NORMAL (>=8 obs a ~15fps ~= 0.5s)
print("\n--- LYING sostenido en NORMAL (>=8 obs consecutivas) por sesion/track ---")
for (sesion, track), regs in sorted(sesiones.items()):
    regs.sort(key=lambda r: r["ts_ns"])
    racha = 0; mejor = 0
    for r in regs:
        if r.get("raw") == "LYING" and r.get("est") == "LYING" and r["status"] == "NORMAL":
            racha += 1; mejor = max(mejor, racha)
        else:
            racha = 0
    if mejor >= 8:
        print(f"{labels.get(sesion,'?'):10s} {sesion} track={track} racha={mejor}")

# Agregado: transiciones a CANDIDATE y su desenlace, por etiqueta
conteo = Counter()
for (sesion, track), regs in sesiones.items():
    regs.sort(key=lambda r: r["ts_ns"])
    estado = "NORMAL"
    for r in regs:
        if r["status"] == "CANDIDATE" and estado != "CANDIDATE":
            conteo[(labels.get(sesion, "?"), "activa")] += 1
        if r["status"] == "CONFIRMED" and estado != "CONFIRMED":
            conteo[(labels.get(sesion, "?"), "confirma")] += 1
        if estado == "CANDIDATE" and r["status"] == "NORMAL":
            conteo[(labels.get(sesion, "?"), f"cancela:{r.get('reason')}")] += 1
        estado = r["status"]
print("\n--- conteos ---")
for k, v in sorted(conteo.items()):
    print(k, v)
