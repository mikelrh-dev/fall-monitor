"""Traza completa de la primera confirmación de ADL_01 y Fall_07 (@15)."""

import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"


def main() -> int:
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    eq = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))
    for eid in ("gmdcsa24__Subject_1_ADL_01", "gmdcsa24__Subject_1_Fall_07",
                "fallvision__f_raw_b_1__B_D_0002", "gmdcsa24__Subject_1_ADL_04"):
        fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, {eid})
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = ShadowRuleEngine(settings=eq)
        impreso = False
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                if tr.fall.event is not None and not impreso:
                    traza = tr.fall.candidate_trace
                    print(eid, "track", tr.track_id, "t=", round(ts / 1e9, 3))
                    if traza is not None:
                        d = asdict(traza)
                        for k in ("activation_source", "descent_ratio",
                                  "shoulder_speed_ratio", "trunk_rotation_deg",
                                  "compression_ratio", "descent_fired",
                                  "shoulder_speed_fired", "trunk_rotation_fired",
                                  "compression_fired", "posture_cue_fired",
                                  "min_descent_ratio",
                                  "min_shoulder_speed_ratio_per_s",
                                  "since_upright_ns", "candidate_elapsed_ns",
                                  "lying_continuity_ns"):
                            print(f"  {k}={d.get(k)}")
                    impreso = True
        if not impreso:
            print(eid, "sin confirmación")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
