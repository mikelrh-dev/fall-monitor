"""Genera las configs candidatas H6 y verifica equivalencia exacta con replay.

Escrive en configs/:
- candidata_h6_ratio06_lying125_experimental.json (conservador @15)
- candidata_h6_ratio03_experimental.json (equilibrado @15)
- candidata_h6_shift20grouping_experimental.json (sensible @15)
Verifica dataclass-equality contra las settings construidas en los replays
(replace sobre visor / shift20) — misma configuración ⇒ mismas decisiones
con el mismo motor determinista. Imprime el overlay lab para h6_sensible.
"""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

VISOR = ROOT / "configs/visor_prueba.json"
SHIFT20 = ROOT / "configs/candidata_s29_shift20_experimental.json"


def escribir(nombre, documento):
    ruta = ROOT / "configs" / nombre
    ruta.write_text(json.dumps(documento, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sha = hashlib.sha256(ruta.read_bytes()).hexdigest()
    print(f"{nombre} sha256={sha}")
    return ruta


def main() -> int:
    visor_doc = json.loads(VISOR.read_text(encoding="utf-8"))
    shift_doc = json.loads(SHIFT20.read_text(encoding="utf-8"))
    cons_doc = json.loads(json.dumps(visor_doc))
    cons_doc["fall"]["recumbent_min_descent_ratio"] = 0.6
    cons_doc["fall"]["lying_confirmation_ns"] = 125_000_000
    eq_doc = json.loads(json.dumps(visor_doc))
    eq_doc["fall"]["recumbent_min_descent_ratio"] = 0.3
    sens_doc = json.loads(json.dumps(shift_doc))
    sens_doc.setdefault("tracking", {})["duplicate_grouping_enabled"] = True
    rutas = {
        "h6_conservador": escribir("candidata_h6_ratio06_lying125_experimental.json", cons_doc),
        "h6_equilibrado": escribir("candidata_h6_ratio03_experimental.json", eq_doc),
        "h6_sensible": escribir("candidata_h6_shift20grouping_experimental.json", sens_doc),
    }
    visor = load_shadow_rule_settings(VISOR)
    shift = load_shadow_rule_settings(SHIFT20)
    esperados = {
        "h6_conservador": replace(visor, fall=replace(
            visor.fall, recumbent_min_descent_ratio=0.6,
            lying_confirmation_ns=125_000_000)),
        "h6_equilibrado": replace(visor, fall=replace(
            visor.fall, recumbent_min_descent_ratio=0.3)),
        "h6_sensible": replace(shift, tracking=replace(
            shift.tracking, duplicate_grouping_enabled=True)),
    }
    for nombre, ruta in rutas.items():
        cargadas = load_shadow_rule_settings(ruta)
        igual = cargadas == esperados[nombre]
        print(f"{nombre}: equivale_a_replay={igual}")
        assert igual, nombre
    # Overlay lab para sensible: diff campo a campo visor -> sensible.
    def diff(a, b, ruta=""):
        out = {}
        for k, va in a.items():
            vb = b.get(k)
            if isinstance(va, dict) and isinstance(vb, dict):
                sub = diff(va, vb, f"{ruta}.{k}")
                if sub:
                    out[k] = sub
            elif va != vb:
                out[k] = vb
        return out

    overlay_sensible = diff(visor_doc, sens_doc)
    print("OVERLAY_LAB_SENSIBLE =", json.dumps(overlay_sensible, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
