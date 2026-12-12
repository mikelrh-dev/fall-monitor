"""Reconstruye la evidencia de cada activacion NORMAL->CANDIDATE en trazas dev.

Aplica la regla del motor (busqueda inversa en ventana 0.1-1.2 s) sobre los
registros crudos de la traza para obtener descenso de cadera/hombro y
velocidad de hombro en el disparo, y el desenlace posterior de la candidata.
"""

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
MAX_VENTANA_S = 1.2
MIN_VENTANA_S = 0.1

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

def altura(r):
    return r["bbox"][3] - r["bbox"][1]

activaciones = []
for (sesion, track), regs in sesiones.items():
    regs.sort(key=lambda r: r["ts_ns"])
    label = labels.get(sesion, "?")
    i = 0
    while i < len(regs):
        r = regs[i]
        if r["status"] == "CANDIDATE" and (i == 0 or regs[i - 1]["status"] != "CANDIDATE"):
            t = r["ts_ns"] / 1e9
            # desenlace: primer CONFIRMED o vuelta a NORMAL posterior
            desenlace = "sigue"
            for r2 in regs[i + 1:]:
                if r2["status"] == "CONFIRMED":
                    desenlace = "confirmada"; break
                if r2["status"] == "NORMAL":
                    desenlace = f"cancelada:{r2.get('reason')}"; break
            # evidencia transicion: refs erguido crudo en ventana, inversa
            ev = None
            if r.get("est") in ("LYING", "SITTING", "STANDING"):
                for ref in reversed(regs[:i]):
                    dt = t - ref["ts_ns"] / 1e9
                    if dt > MAX_VENTANA_S:
                        break
                    if dt < MIN_VENTANA_S or ref.get("raw") not in ("STANDING", "SITTING"):
                        continue
                    if ref.get("hip_y") is None or r.get("hip_y") is None:
                        continue
                    h = altura(ref)
                    if h <= 0:
                        continue
                    desc = (r["hip_y"] - ref["hip_y"]) / h
                    vel = ((r["shoulder_y"] - ref["shoulder_y"]) / h) / dt if dt else 0
                    if desc >= 0.05 or vel >= 0.35:
                        ev = ("transicion", desc, vel)
                        break
            if ev is None and r.get("raw") == "LYING":
                for ref in reversed(regs[:i]):
                    dt = t - ref["ts_ns"] / 1e9
                    if dt > MAX_VENTANA_S:
                        break
                    if dt < MIN_VENTANA_S or ref.get("raw") != "LYING":
                        continue
                    # torso aprox: altura bbox *? usar hip_deg no; descenso relativo a altura
                    h = altura(ref)
                    if h <= 0:
                        continue
                    desc = (r["hip_y"] - ref["hip_y"]) / h
                    ev = ("recumb_like_altura", desc, None)
                    break
            activaciones.append((label, sesion, track, t, r.get("est"), r.get("raw"), ev, desenlace))
        i += 1

print("--- Activaciones en sesiones not_fallen (todas) ---")
for a in activaciones:
    if a[0] == "not_fallen":
        print(f"{a[1][-45:]} trk{a[2]} t={a[3]:.2f} est={a[4]} raw={a[5]} ev={a[6]} -> {a[7]}")

print("\n--- Activaciones CONFIRMADAS en fall (evidencia en disparo) ---")
conf = [a for a in activaciones if a[0] == "fall" and a[7] == "confirmada"]
desc = [a[6][1] for a in conf if a[6] and a[6][1] is not None]
vel = [a[6][2] for a in conf if a[6] and a[6][2] is not None]
tipos = defaultdict(int)
for a in conf:
    tipos[a[6][0] if a[6] else "sin_ev_reconstruida"] += 1
print("tipos:", dict(tipos))
if desc:
    print(f"desc n={len(desc)} min={min(desc):.2f} p25={statistics.quantiles(desc, n=4)[0]:.2f} med={statistics.median(desc):.2f}")
if vel:
    print(f"vel_hombro n={len(vel)} min={min(vel):.2f} p25={statistics.quantiles(vel, n=4)[0]:.2f} med={statistics.median(vel):.2f} "
          f"<0.35: {sum(1 for v in vel if v < 0.35)}/{len(vel)}")

print("\n--- Activaciones fall sin cambios en not_fallen: resumen desenlaces ---")
from collections import Counter
c = Counter((a[0], a[7].split(':')[0]) for a in activaciones)
for k, v in sorted(c.items()):
    print(k, v)
