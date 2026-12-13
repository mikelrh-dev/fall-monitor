"""Resumen de traza JSONL: transiciones y angulos de cadera por ventana."""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

ruta = Path(sys.argv[1])
filas = [json.loads(linea) for linea in ruta.read_text(encoding="utf-8").splitlines() if linea.strip()]
print(f"registros={len(filas)} sesiones={sorted({f['session'] for f in filas})}")
eventos = [f for f in filas if f["event"]]
print("eventos:", [(round(f["ts_ns"] / 1e9, 2), f["track"], f["hip_deg"]) for f in eventos])
for f in filas:
    if f["status"] != "NORMAL" or f["event"]:
        print(f"t={f['ts_ns']/1e9:6.2f} T{f['track']} {f['status']:9s} raw={f['raw']} est={f['est']} "
              f"cadera={f['hip_deg']} ev={f['event']} razon={f['reason']}")
# Angulos en registros de estado no-NORMAL con hip_deg
angulos = [f["hip_deg"] for f in filas if f["hip_deg"] is not None and f["status"] != "NORMAL"]
if angulos:
    print(f"cadera en no-NORMAL: n={len(angulos)} mediana={statistics.median(angulos):.0f} "
          f"p10={sorted(angulos)[len(angulos)//10]:.0f} p90={sorted(angulos)[-len(angulos)//10]:.0f}")
