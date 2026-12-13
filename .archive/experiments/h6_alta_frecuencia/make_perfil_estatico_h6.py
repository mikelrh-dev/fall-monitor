"""Genera el perfil equilibrado+supresión estática y verifica equivalencia."""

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
    eq_path = ROOT / "configs/candidata_h6_ratio03_experimental.json"
    doc = json.loads(eq_path.read_text(encoding="utf-8"))
    doc.setdefault("tracking", {})["static_track_suppression_enabled"] = True
    ruta = ROOT / "configs/candidata_h6_equilibrado_estatico_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    eq = load_shadow_rule_settings(eq_path)
    esperado = replace(eq, tracking=replace(
        eq.tracking, static_track_suppression_enabled=True))
    cargado = load_shadow_rule_settings(ruta)
    print(f"equivale_a_replace={cargado == esperado}")
    assert cargado == esperado
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
