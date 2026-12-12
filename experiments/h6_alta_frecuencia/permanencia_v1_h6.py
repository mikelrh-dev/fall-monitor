"""Permanencia O6 solo para V1 (conditional_confirmation) sobre corregida@max."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from experiments.s25_motor import permanencia_o6  # noqa: E402

DERIVED_ID = "e2ac23d3e277491b40c36f07e8400f37a799e198aa212d5997953f34f041c0e6"

def main() -> int:
    conjunto_fijo, hash_fijo = permanencia_o6._cargar_conjunto_fijo()
    permanencia_o6.CACHE_ROOT = HERE / "cache_corregida"
    permanencia_o6.CACHE_DEFINITIVA_ID = DERIVED_ID
    payload = {
        "nombre": "v1_condicional",
        "overlay": {"fall": {
            "conditional_confirmation_enabled": True,
            "conditional_confirmation_on_no_prior_upright": True,
            "conditional_confirmation_extra_ns": 250_000_000}},
        "conjunto_fijo": conjunto_fijo, "incluir_variantes": False}
    resultado = permanencia_o6._evaluar_configuracion(payload)
    resumen = resultado.get("resumen") or resultado
    salida = HERE / "salidas/permanencia_v1_h6.json"
    salida.write_text(json.dumps({"cache": DERIVED_ID, "hash": hash_fijo,
                                   "resultado": resumen}, indent=1, ensure_ascii=False),
                      encoding="utf-8")
    print(json.dumps({k: resumen.get(k) for k in ("detector", "falsas_alertas", "guarda")},
                     ensure_ascii=False)[:700])
    print(f"-> {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
