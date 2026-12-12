"""Transiciones y evento de una sesion de la traza dev (filtro por substring)."""

import json
import sys
from pathlib import Path

ruta = Path(sys.argv[1])
sub = sys.argv[2]
filas = [json.loads(l) for l in ruta.read_text(encoding="utf-8").splitlines() if l.strip()]
filas = [f for f in filas if sub in f.get("session", "")]
print(f"registros sesion {sub}: {len(filas)}")
for f in filas:
    if f.get("kind") or f.get("changed") or f.get("event"):
        print(f"t={f['ts_ns']/1e9:6.2f} T{f.get('track')} {f.get('status')} raw={f.get('raw')} "
              f"est={f.get('est')} cadera={f.get('hip_deg')} muslo={f.get('thigh_deg')} "
              f"tronco={f.get('trunk_deg')} hip_y={f.get('hip_y')} ev={f.get('event')} razon={f.get('reason')}")
