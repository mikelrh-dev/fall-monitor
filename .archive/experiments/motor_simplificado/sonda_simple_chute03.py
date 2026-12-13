"""Traza del motor simple en chute03_cam4 (cache15): estados por frame."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/h6_alta_frecuencia", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
import entrega_v2.reglas.motor_sombra  # noqa: E402,F401
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
H6 = ROOT / "experiments/h6_alta_frecuencia"
EID = "mcfd__chute03_cam4"


def main() -> int:
    settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, {EID})
    header, frames = fuentes[EID]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = SimpleRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=EID)
        for tr in upd.tracks:
            if tr.fall.status.value != "NORMAL" or tr.fall.event is not None:
                print(f"t={ts/1e9:6.2f} T{tr.track_id} raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                      f"est={tr.stabilized_posture.posture.value} {tr.fall.status.value} "
                      f"ev={tr.fall.event is not None} razon={tr.fall.reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
