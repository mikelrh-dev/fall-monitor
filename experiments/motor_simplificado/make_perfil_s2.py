"""Perfil motor simplificado S2: acumulativo dedup + gap unico 750 ms."""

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

GAP = 750_000_000


def main() -> int:
    src = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json"
    doc = json.loads(src.read_text(encoding="utf-8"))
    fall = doc.setdefault("fall", {})
    fall["max_gap_ns"] = GAP
    fall["pose_gap_tolerance_ns"] = GAP
    fall["candidate_unknown_tolerance_ns"] = GAP
    ruta = ROOT / "configs/motor_simplificado_s2_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    base = load_shadow_rule_settings(src)
    esperado = replace(base, fall=replace(
        base.fall, max_gap_ns=GAP, pose_gap_tolerance_ns=GAP,
        candidate_unknown_tolerance_ns=GAP))
    cargado = load_shadow_rule_settings(ruta)
    print(f"equivale_a_replace={cargado == esperado}")
    assert cargado == esperado
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
