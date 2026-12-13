"""H6.8 permanencia: arnés O6 sobre la caché corregida (misma guarda fija).

Monkeypatch de CACHE_ROOT/ID hacia cache_corregida/e2ac23d3… (patrón
permanencia_r4.py). Conjunto fijo de 217 ids inalterado. Configs: c2,
shift20 (overlay s41) y c2+ratio06 (overlay de 1 campo, el Pareto de H6.5).
Solo lectura de cachés; escribe salidas/permanencia_h6.json.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/s41"):
    sys.path.insert(0, str(p))

from experiments.s25_motor import permanencia_o6  # noqa: E402
from experiments.s41.replay_resumenes_s41 import PERFILES as PERFILES_S41  # noqa: E402

DERIVED_ID = "e2ac23d3e277491b40c36f07e8400f37a799e198aa212d5997953f34f041c0e6"
SALIDA = HERE / "salidas/permanencia_h6.json"


def main() -> int:
    conjunto_fijo, hash_fijo = permanencia_o6._cargar_conjunto_fijo()
    print(f"conjunto fijo: {len(conjunto_fijo)} ids hash={hash_fijo}", flush=True)
    overlays = {n: o for n, o, _ in PERFILES_S41}
    configs = {
        "c2": dict(overlays["c2"]),
        "shift20": dict(overlays["shift20"]),
        "c2_ratio06": {"fall": {"recumbent_min_descent_ratio": 0.6}},
    }
    permanencia_o6.CACHE_ROOT = HERE / "cache_corregida"
    permanencia_o6.CACHE_DEFINITIVA_ID = DERIVED_ID

    resultados = {}
    for nombre, overlay in configs.items():
        payload = {"nombre": nombre, "overlay": overlay,
                   "conjunto_fijo": conjunto_fijo, "incluir_variantes": False}
        resultado = permanencia_o6._evaluar_configuracion(payload)
        resumen = resultado.get("resumen") or resultado
        resultados[nombre] = resumen
        print(nombre, json.dumps(resumen, ensure_ascii=False)[:600], flush=True)

    SALIDA.write_text(json.dumps({
        "cache_corregida": DERIVED_ID, "hash_conjunto_fijo": hash_fijo,
        "resultados": resultados}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"-> {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
