"""Ancla de activacion en la confirmacion de Office_23 (cache15)."""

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
EID = "le2i__Office_video_23"


def main() -> int:
    settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, {EID})
    header, frames = fuentes[EID]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = SimpleRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=EID)
        for tr in upd.tracks:
            ctx = engine._contexts.get(tr.track_id)
            if tr.fall.event is not None:
                print(f"CONFIRMA t={ts/1e9:.2f} track={tr.track_id} onset_hip={ctx.activation_hip_y} "
                      f"onset_h={ctx.activation_height} onset_ns={ctx.onset_ns} "
                      f"candidate_start={ctx.candidate_start_ns} fuente={ctx.source} "
                      f"descent_act={ctx.descent_ratio} speed_act={ctx.shoulder_speed}")
            if tr.fall.status.value == "CANDIDATE" and ctx is not None and ctx.candidate_start_ns == ts:
                print(f"ACTIVA t={ts/1e9:.2f} track={tr.track_id} onset_hip={ctx.activation_hip_y} "
                      f"onset_h={ctx.activation_height} fuente={ctx.source} "
                      f"descent={ctx.descent_ratio} speed={ctx.shoulder_speed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
