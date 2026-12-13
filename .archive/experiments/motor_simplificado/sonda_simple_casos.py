"""Traza resumida del motor simple en eventos FN representativos."""

import sys
from collections import Counter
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
EVENTOS = ["mcfd__chute01_cam1", "fallvision__f_raw_b_1__B_D_0002", "gmdcsa24__Subject_1_Fall_09"]


def main() -> int:
    settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(EVENTOS))
    for eid in EVENTOS:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = SimpleRuleEngine(settings=settings)
        conteo = Counter()
        transiciones = []
        previo = {}
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                conteo[(tr.raw_posture.posture.value if tr.raw_posture else None,
                        tr.stabilized_posture.posture.value, tr.fall.status.value)] += 1
                estado = tr.fall.status.value
                if previo.get(tr.track_id) != estado:
                    transiciones.append(
                        f"t={ts/1e9:.2f} T{tr.track_id} {previo.get(tr.track_id)}->{estado} "
                        f"raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                        f"est={tr.stabilized_posture.posture.value} razon={tr.fall.reason}")
                    previo[tr.track_id] = estado
        print(f"== {eid}")
        for linea in transiciones[:25]:
            print(" ", linea)
        print("  top:", conteo.most_common(5))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
