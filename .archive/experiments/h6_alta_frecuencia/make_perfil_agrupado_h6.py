"""Genera el perfil acumulativo v2 (+agrupacion duplicados +recovery 2s)."""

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
    src = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_experimental.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    doc.setdefault("tracking", {})["duplicate_grouping_enabled"] = True
    doc.setdefault("fall", {})["recovery_ns"] = 2_000_000_000
    ruta = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    d005 = load_shadow_rule_settings(src)
    esperado = replace(d005, fall=replace(d005.fall, recovery_ns=2_000_000_000),
                       tracking=replace(d005.tracking,
                                        duplicate_grouping_enabled=True))
    cargado = load_shadow_rule_settings(ruta)
    print(f"equivale_a_replace={cargado == esperado}")
    assert cargado == esperado
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
