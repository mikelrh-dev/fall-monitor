"""Inventario objetivo: parametros consultados por el motor simple + complejidad."""

import re
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0, str(ROOT / "src"))
from entrega_v2.reglas.configuracion import (
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
)
from entrega_v2.reglas.evento_caida import FallDetector
from entrega_v2.reglas.motor_simple import _SimpleContext, SimpleRuleEngine
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine, _TrackContext

simple_src = (ROOT / "src/entrega_v2/reglas/motor_simple.py").read_text(encoding="utf-8")
consultados = set(re.findall(r"settings\.(tracking|fall|posture|stabilization)\.(\w+)", simple_src))
for seccion in ("tracking", "fall", "posture", "stabilization"):
    consultados |= {(seccion, m) for m in re.findall(rf"\b{seccion}\.(\w+)", simple_src)}
consultados = sorted(consultados)
print("SIMPLE consulta (seccion.campo):")
for sec, campo in consultados:
    print(f"  {sec}.{campo}")

totales = {
    "tracking": TrackingRuleSettings,
    "fall": FallRuleSettings,
    "posture": PostureRuleSettings,
    "stabilization": StabilizationRuleSettings,
}
print("\nIGNORADOS por el simple (definidos en settings, nunca leidos en motor_simple.py):")
for sec, cls in totales.items():
    ignorados = [f.name for f in fields(cls)
                 if (sec, f.name) not in consultados]
    print(f"  {sec} ({len(ignorados)}/{len(fields(cls))}): {ignorados}")

def lineas(ruta):
    return len((ROOT / ruta).read_text(encoding="utf-8").splitlines())

print("\nCOMPLEJIDAD:")
print(f"  lineas motor_simple.py={lineas('src/entrega_v2/reglas/motor_simple.py')}")
print(f"  lineas motor_sombra.py={lineas('src/entrega_v2/reglas/motor_sombra.py')}")
print(f"  lineas evento_caida.py={lineas('src/entrega_v2/reglas/evento_caida.py')}")
print(f"  campos _SimpleContext={len(fields(_SimpleContext))} vs _TrackContext(FallDetector aparte)={len(fields(_TrackContext))}")
print(f"  campos ShadowRuleSettings totales={sum(len(fields(c)) for c in totales.values())}")
print(f"  estados simple: NORMAL/CANDIDATE/CONFIRMED (3) + timers: candidate_timeout, gap, recovery, lying_confirmation")
print(f"  imports motor_simple: {len(re.findall(r'^from |^import ', simple_src, re.M))} lineas de import")
