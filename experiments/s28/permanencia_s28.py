"""S28/F1: permanence guard for continuity candidates.

Reuses the O6 guard machinery verbatim (_evaluar_configuracion,
_cargar_conjunto_fijo) with S28 overlays: C2 anchor, c8 reference, the
C2 gap combo (fall750+track1250) and c8+fall750. References: fixed set
194/217 alerts and 43 false permanence alerts (S25/O6, re-verified in
S27); adjustment for S28: no increase in falses, fixed reference held.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s28/permanencia_s28.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.permanencia_o6 import (  # noqa: E402
    _cargar_conjunto_fijo,
    _evaluar_configuracion,
)

SALIDA = (
    ROOT / "experiments" / "s28" / "salidas" / "permanencia_s28.json"
)

_C8 = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
    },
}

CONFIGURACIONES = (
    ("ancla_c2", {}),
    ("ref_c8", dict(_C8)),
    ("gap_combo_c2", {
        "fall": {"max_gap_ns": 750_000_000},
        "tracking": {"max_gap_ns": 1_250_000_000},
    }),
    ("c8_gap_fall750", {
        "posture": dict(_C8["posture"]),
        "fall": {**_C8["fall"], "max_gap_ns": 750_000_000},
    }),
)


def main() -> int:
    conjunto_fijo, hash_ids = _cargar_conjunto_fijo()
    resultados = []
    for nombre, overlay in CONFIGURACIONES:
        inicio = time.perf_counter()
        resultado = _evaluar_configuracion(
            {
                "nombre": nombre,
                "overlay": overlay,
                "conjunto_fijo": conjunto_fijo,
                "incluir_variantes": False,
            }
        )
        resultado["duracion_s"] = time.perf_counter() - inicio
        resultados.append(resultado)
        resumen = resultado["resumen"]
        print(
            f"{nombre:18s} fijas {resumen['conjunto_fijo']['alertas']}"
            f"/{resumen['conjunto_fijo']['n']} "
            f"falsas {resumen['falsas_alertas']['total']} "
            f"detector={resumen['detector']} "
            f"({resultado['duracion_s']:.1f}s)"
        )
    payload = {
        "metadata": {
            "descripcion": (
                "S28/F1 permanence guard for continuity candidates, reusing "
                "S25/O6 machinery verbatim. References: fixed set 194/217 "
                "alerts, 43 false permanence alerts."
            ),
            "conjunto_fijo_hash": hash_ids,
            "n_conjunto_fijo": len(conjunto_fijo),
        },
        "resultados": resultados,
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"OK -> {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
