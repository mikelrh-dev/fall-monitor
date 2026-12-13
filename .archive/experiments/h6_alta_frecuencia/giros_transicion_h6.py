"""Giros por veredicto: base vs descent005 y base vs paired (@15 cache15)."""

import csv
import json
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"


def main() -> int:
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    base = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))
    variantes = {
        "descent005": replace(base, fall=replace(base.fall, min_descent_ratio=0.05)),
        "paired": replace(base, fall=replace(
            base.fall, motion_activation_mode="paired_vertical")),
    }
    giros = {nombre: [] for nombre in variantes}
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        pred_base = bool(ab.reproducir(evento, base)["predicted_any"])
        for nombre, settings in variantes.items():
            pred = bool(ab.reproducir(evento, settings)["predicted_any"])
            if pred != pred_base:
                giros[nombre].append({"event_id": eid, "label": evento["label"],
                                      "base": pred_base, "variante": pred})
    for nombre, lista in giros.items():
        print(f"== {nombre}: {len(lista)} giros")
        for g in lista:
            print(f"  {g['label']:10s} base={g['base']} var={g['variante']} {g['event_id']}")
    (HERE / "salidas/giros_transicion_h6.json").write_text(
        json.dumps(giros, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
