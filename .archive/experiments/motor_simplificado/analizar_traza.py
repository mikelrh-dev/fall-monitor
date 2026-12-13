"""Ventana de evidencia en traza completa: angulos por frame (Office23)."""

import json
import sys
from pathlib import Path

ruta = Path(sys.argv[1])
filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
eventos = [f for f in filas if f.get("event")]
print("eventos:", [(round(f["ts_ns"] / 1e9, 2), f["track"]) for f in eventos])
if eventos:
    t_ev = eventos[0]["ts_ns"]
    print("frames 3s antes del evento (track del evento):")
    for f in filas:
        if f.get("kind"):
            continue
        if f["track"] == eventos[0]["track"] and t_ev - 3_000_000_000 <= f["ts_ns"] <= t_ev:
            print(f"t={f['ts_ns']/1e9:6.2f} raw={f['raw']:9s} est={f['est']:9s} {f['status']:9s} "
                  f"cadera={f['hip_deg']} muslo={f['thigh_deg']} rodilla={f['knee_deg']} "
                  f"tronco={f['trunk_deg']} ev={f['event']}")
