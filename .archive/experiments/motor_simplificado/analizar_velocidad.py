"""Velocidad de descenso de cadera en ventana de evidencia (trazas v3)."""

import json
import sys
from pathlib import Path

ruta = Path(sys.argv[1])
sesion_sub = sys.argv[2]
filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
filas = [f for f in filas if f.get("session", "").endswith(sesion_sub) and not f.get("kind")]
eventos = [f for f in filas if f.get("event")]
print("eventos:", [(round(f["ts_ns"] / 1e9, 2), f["track"]) for f in eventos])
if not eventos:
    raise SystemExit(0)
t_ev = eventos[0]["ts_ns"]
track = eventos[0]["track"]
ventana = [f for f in filas if f["track"] == track and t_ev - 2_000_000_000 <= f["ts_ns"] <= t_ev]
prev = None
for f in ventana:
    vel = ""
    if prev is not None and f["hip_y"] is not None and prev["hip_y"] is not None:
        dt = (f["ts_ns"] - prev["ts_ns"]) / 1e9
        if dt > 0:
            vel = f" v_cadera={(f['hip_y']-prev['hip_y'])/dt:7.0f}px/s"
    print(f"t={f['ts_ns']/1e9:6.2f} {f['status']:9s} raw={f['raw']:9s} est={f['est']:9s} "
          f"cadera={f['hip_deg']} muslo={f['thigh_deg']} tronco={f['trunk_deg']} "
          f"hip_y={f['hip_y']}{vel}")
    prev = f
