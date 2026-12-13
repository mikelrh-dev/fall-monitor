"""Perfil motor_simple_v1: nucleo simple sobre la base acumulativa dedup."""

import hashlib
import json
import sys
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
    fall["lying_confirmation_ns"] = 125_000_000
    fall["max_gap_ns"] = GAP
    fall["pose_gap_tolerance_ns"] = GAP
    fall["candidate_unknown_tolerance_ns"] = GAP
    tracking = doc.setdefault("tracking", {})
    tracking["episode_inheritance_enabled"] = True
    tracking["fall_dedup_window_ns"] = 0
    ruta = ROOT / "configs/motor_simple_v1_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    cargado = load_shadow_rule_settings(ruta)
    assert cargado.fall.lying_confirmation_ns == 125_000_000
    assert cargado.tracking.episode_inheritance_enabled is True
    print("verificado: confirmacion 125ms, gap unico 750ms, herencia on")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
