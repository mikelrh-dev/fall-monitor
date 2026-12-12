"""S27/F6: permanence guard for the recommended experimental candidate.

Reuses the O6 guard machinery verbatim (_evaluar_configuracion,
_cargar_conjunto_fijo, resumir_eventos) with S27 candidate overlays:
the C2 anchor (overlay {}), the recommended candidate c8
(lying-wins-side-conflict + transition sequence samples>=2/span0) and
the stress combo c1 (continuous score floor -0.30 + conflict), whose
posture changes are the largest. Guard reference: fixed set alerts
194/217 and 43 false permanence alerts (S25/O6); user adjustment 7
requires falses not to increase and the fixed reference to hold.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s27/permanencia_candidata_s27.py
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
    ROOT / "experiments" / "s27" / "salidas" / "permanencia_candidata_s27.json"
)

CONFIGURACIONES = (
    ("ancla_c2", {}),
    ("c8_conflicto_sb", {
        "posture": {
            "lying_wins_side_conflict": True,
            "lying_conflict_min_trunk_margin": 0.0,
        },
        "fall": {
            "transition_sequence_enabled": True,
            "transition_min_lying_samples": 2,
            "transition_min_lying_span_ns": 0,
        },
    }),
    ("c1_score30_conflicto", {
        "posture": {
            "lying_score_enabled": True,
            "lying_score_tau": 0.0,
            "lying_score_floor": -0.30,
            "lying_wins_side_conflict": True,
            "lying_conflict_min_trunk_margin": 0.0,
        },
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
            f"{nombre:24s} fijas {resumen['conjunto_fijo']['alertas']}"
            f"/{resumen['conjunto_fijo']['n']} "
            f"falsas {resumen['falsas_alertas']['total']} "
            f"guarda={resumen['guarda']} "
            f"detector={resumen['detector']} "
            f"({resultado['duracion_s']:.1f}s)"
        )
    payload = {
        "metadata": {
            "descripcion": (
                "S27/F6 permanence guard for candidate overlays, reusing "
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
