"""Permanencia O6 sobre la caché derivada a 15 FPS (c2 y c2+ratio06)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from experiments.s25_motor import permanencia_o6  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/permanencia15_h6.json"


def main() -> int:
    conjunto_fijo, hash_fijo = permanencia_o6._cargar_conjunto_fijo()
    permanencia_o6.CACHE_ROOT = HERE / "cache15"
    permanencia_o6.CACHE_DEFINITIVA_ID = CACHE15_ID
    configs = {
        "c2_15": {},
        "c2_ratio06_15": {"fall": {"recumbent_min_descent_ratio": 0.6}},
    }
    resultados = {}
    for nombre, overlay in configs.items():
        payload = {"nombre": nombre, "overlay": overlay,
                   "conjunto_fijo": conjunto_fijo, "incluir_variantes": False}
        resultado = permanencia_o6._evaluar_configuracion(payload)
        resumen = resultado.get("resumen") or resultado
        resultados[nombre] = resumen
        print(nombre, json.dumps({k: resumen.get(k) for k in
                                  ("detector", "falsas_alertas", "guarda")},
                                 ensure_ascii=False)[:500], flush=True)
    SALIDA.write_text(json.dumps({"cache15": CACHE15_ID, "hash": hash_fijo,
                                   "resultados": resultados}, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"-> {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
