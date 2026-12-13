"""Perfil estricto original: defaults de codigo de FallRuleSettings."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import ShadowRuleSettings  # noqa: E402


def main() -> int:
    doc = asdict(ShadowRuleSettings())
    ruta = ROOT / "configs/motor_estricto_original_experimental.json"
    ruta.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{ruta.name} sha256={hashlib.sha256(ruta.read_bytes()).hexdigest()}")
    print("fall:", {k: doc["fall"][k] for k in (
        "motion_activation_mode", "require_posture_cue", "min_descent_ratio",
        "lying_confirmation_ns", "recumbent_activation_enabled")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
