"""Perfil acumulativo v3: agrupado + dedup espacial/temporal."""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402


def main() -> int:
    src = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_experimental.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc.setdefault("tracking", {})["fall_dedup_window_ns"] = 15_000_000_000
    doc["tracking"]["fall_dedup_max_center_dist_rel"] = 0.75
    ruta = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    base = load_shadow_rule_settings(src)
    esperado = replace(base, tracking=replace(
        base.tracking, fall_dedup_window_ns=15_000_000_000,
        fall_dedup_max_center_dist_rel=0.75))
    cargado = load_shadow_rule_settings(ruta)
    print(f"equivale_a_replace={cargado == esperado}")
    assert cargado == esperado
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
