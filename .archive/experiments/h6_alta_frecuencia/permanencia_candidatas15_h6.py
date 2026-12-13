"""Permanencia O6 @15 para ratio0.3@62.5ms y ratio0.6@125ms (cache15)."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from experiments.s25_motor import permanencia_o6  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/permanencia_candidatas15_h6.json"


def main() -> int:
    conjunto_fijo, hash_fijo = permanencia_o6._cargar_conjunto_fijo()
    permanencia_o6.CACHE_ROOT = HERE / "cache15"
    permanencia_o6.CACHE_DEFINITIVA_ID = CACHE15_ID
    configs = {
        "ratio03_lying62_15": {"fall": {"recumbent_min_descent_ratio": 0.3}},
        "ratio06_lying125_15": {"fall": {"recumbent_min_descent_ratio": 0.6,
                                         "lying_confirmation_ns": 125_000_000}},
    }
    resultados = {}
    for nombre, overlay in configs.items():
        payload = {"nombre": nombre, "overlay": overlay,
                   "conjunto_fijo": conjunto_fijo, "incluir_variantes": False}
        resultado = permanencia_o6._evaluar_configuracion(payload)
        resumen = resultado.get("resumen") or resultado
        resultados[nombre] = resumen
        print(nombre, resumen.get("detector"), "falsas=", resumen.get("falsas_alertas", {}).get("total"),
              "fijo=", resumen.get("guarda", {}).get("alertas_conjunto_fijo"), flush=True)
    SALIDA.write_text(json.dumps({"cache15": CACHE15_ID, "hash": hash_fijo,
                                   "resultados": resultados}, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(f"-> {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
