"""Confirmaciones de chute03_cam4 con bbox (tolerancia espacial dedup)."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
EID = "mcfd__chute03_cam4"


def main() -> int:
    settings = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_experimental.json")
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, {EID})
    header, frames = fuentes[EID]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = ShadowRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=EID)
        for tr in upd.tracks:
            if tr.fall.event is not None:
                x1, y1, x2, y2 = tr.detection.bbox
                traza = tr.fall.candidate_trace
                print(f"CONFIRMA t={ts/1e9:.2f} track={tr.track_id} "
                      f"centro=({(x1+x2)/2:.0f},{(y1+y2)/2:.0f}) alto={y2-y1:.0f} "
                      f"fuente={traza.activation_source if traza else None}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
