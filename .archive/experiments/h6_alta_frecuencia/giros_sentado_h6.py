"""Identifica eventos cuyo veredicto gira con sitting_wins (@15, cache15)."""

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
    sentado = replace(base, posture=replace(
        base.posture, sitting_wins_side_conflict=True))
    giros = []
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        r_base = ab.reproducir(evento, base)
        r_sent = ab.reproducir(evento, sentado)
        if bool(r_base["predicted_any"]) != bool(r_sent["predicted_any"]):
            giros.append({"event_id": eid, "label": evento["label"],
                          "base": bool(r_base["predicted_any"]),
                          "sentado": bool(r_sent["predicted_any"])})
            print(giros[-1], flush=True)
    print(f"total giros: {len(giros)}")
    (HERE / "salidas/giros_sentado_h6.json").write_text(
        json.dumps(giros, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
