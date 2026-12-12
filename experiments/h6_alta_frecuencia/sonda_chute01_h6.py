"""Trazas de confirmaciones/recuperaciones en chute01_cam1 (cache15)."""

import sys
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
EID = "mcfd__chute01_cam1"


def main() -> int:
    settings = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_experimental.json")
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, {EID})
    header, frames = fuentes[EID]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = ShadowRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=EID)
        for tr in upd.tracks:
            if tr.fall.event is not None:
                traza = tr.fall.candidate_trace
                print(f"CONFIRMA t={ts/1e9:.2f} track={tr.track_id} "
                      f"fuente={traza.activation_source if traza else None} "
                      f"descent={traza.descent_ratio if traza else None}",
                      flush=True)
            if tr.fall.reason in ("recuperacion_observada", "rearme_observado"):
                print(f"{tr.fall.reason} t={ts/1e9:.2f} track={tr.track_id} "
                      f"raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                      f"est={tr.stabilized_posture.posture.value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
