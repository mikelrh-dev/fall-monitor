"""Traza simple en chute05/chute08 (cache15): transiciones de estado."""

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


def main() -> int:
    settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
    for eid in ("mcfd__chute05_cam4", "mcfd__chute08_cam3"):
        fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, {eid})
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = SimpleRuleEngine(settings=settings)
        print(f"== {eid}")
        previo = {}
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                clave = tr.fall.status.value
                if previo.get(tr.track_id) != clave or tr.fall.event is not None:
                    print(f"  t={ts/1e9:6.2f} T{tr.track_id} {previo.get(tr.track_id)}->{clave} "
                          f"raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                          f"est={tr.stabilized_posture.posture.value} ev={tr.fall.event is not None} "
                          f"razon={tr.fall.reason}", flush=True)
                    previo[tr.track_id] = clave
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
