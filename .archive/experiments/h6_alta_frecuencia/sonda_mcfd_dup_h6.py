"""Confirmaciones por evento MCFD con bbox (diagnostico de duplicados)."""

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
EVENTOS = ["mcfd__chute03_cam4", "mcfd__chute06_cam3", "mcfd__chute07_cam3",
           "mcfd__chute01_cam1", "mcfd__chute02_cam1", "mcfd__chute04_cam4",
           "mcfd__chute05_cam4", "mcfd__chute08_cam3"]


def main() -> int:
    settings = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json")
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(EVENTOS))
    for eid in EVENTOS:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = ShadowRuleEngine(settings=settings)
        print(f"== {eid}")
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                if tr.fall.event is not None:
                    x1, y1, x2, y2 = tr.detection.bbox
                    traza = tr.fall.candidate_trace
                    print(f"  t={ts/1e9:6.2f} track={tr.track_id} "
                          f"centro=({(x1+x2)/2:.0f},{(y1+y2)/2:.0f}) alto={y2-y1:.0f} "
                          f"fuente={traza.activation_source if traza else None} "
                          f"suprimido={tr.fall.reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
