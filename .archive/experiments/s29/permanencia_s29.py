"""S29/F3: permanence guard for the recalibration candidates.

Reuses the O6 guard machinery verbatim (_evaluar_configuracion,
_cargar_conjunto_fijo) with S29 overlays: C2 anchor, c8gap base, the
supported OFAT field (c8gap+trunk20) and the two supported combos with
the highest recall (trunk+shift, trunk+hits). References: fixed set
194/217 alerts and 43 false permanence alerts; no increase allowed.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s29/permanencia_s29.py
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
from experiments.s27.variantes_s27 import _fusionar  # noqa: E402

SALIDA = ROOT / "experiments" / "s29" / "salidas" / "permanencia_s29.json"

_C8GAP = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
        "max_gap_ns": 750_000_000,
    },
}
_TRUNK20 = {"posture": {"lying_trunk_min_deg": 20}}
_SHIFT20 = {"tracking": {"max_center_shift": 2.0}}
_HITS1 = {"tracking": {"multi_track_min_hits": 1}}

CONFIGURACIONES = (
    ("ancla_c2", {}),
    ("ref_c8gap", dict(_C8GAP)),
    ("c8gap_trunk20", _fusionar(_C8GAP, _TRUNK20)),
    ("combo_trunk_shift", _fusionar(_C8GAP, _TRUNK20, _SHIFT20)),
    ("combo_trunk_hits", _fusionar(_C8GAP, _TRUNK20, _HITS1)),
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
            f"{nombre:20s} fijas {resumen['conjunto_fijo']['alertas']}"
            f"/{resumen['conjunto_fijo']['n']} "
            f"falsas {resumen['falsas_alertas']['total']} "
            f"detector={resumen['detector']} "
            f"({resultado['duracion_s']:.1f}s)"
        )
    payload = {
        "metadata": {
            "descripcion": (
                "S29/F3 permanence guard for recalibration candidates, "
                "reusing S25/O6 machinery verbatim. References: fixed "
                "set 194/217 alerts, 43 false permanence alerts."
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
