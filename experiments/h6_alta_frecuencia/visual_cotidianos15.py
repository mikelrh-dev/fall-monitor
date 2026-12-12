"""Contraste visual: 4 FP cotidianos a 15 FPS (2 eliminados por ratio06, 2 persisten).

Localiza la primera confirmación C2@15 de cada evento en la caché corregida
derivada a 15 y extrae fotogramas del original en confirm-0,3s/+0,5s/+1,5s.
Solo diagnóstico visual; sin inferencia nueva (replay de motor sobre caché).
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import cv2  # noqa: E402
import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import iter_event_frames  # noqa: E402
from entrega_v2.experimentacion.predicciones import load_video_events  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

EVENTOS = [
    "fallvision__nf_raw_b_1__B_N_121_resized",
    "fallvision__nf_raw_b_1__B_N_141_resized",
    "gmdcsa24__Subject_1_ADL_04",
    "fallvision__nf_raw_c_1__C_D_0025",
]
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/auditoria_h6_6"


def primera_confirmacion(evento, settings):
    engine = ShadowRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
        for track in update.tracks:
            if track.fall.event is not None:
                return track.fall.event.event_ns
    return None


def main() -> int:
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(EVENTOS))
    settings = ab.variantes()["aggr2_visor"]
    originales = load_video_events(
        ROOT / "data/manifests/splits_v4.csv",
        Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data"), split="train",
        event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv")
    por_id = {e["event_id"]: e for e in originales}
    SALIDA.mkdir(parents=True, exist_ok=True)
    informe = {}
    for eid in EVENTOS:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        cts = primera_confirmacion(evento, settings)
        informe[eid] = {"confirm_ts_c2_15": cts}
        if cts is None:
            print(f"{eid}: sin confirmación C2@15", flush=True)
            continue
        objetivos = [(max(0, cts - 300_000_000), "m03"), (cts + 500_000_000, "p05"),
                     (cts + 1_500_000_000, "p15")]
        pendientes = list(objetivos)
        for _fi, ts, imagen in iter_event_frames(por_id[eid]):
            while pendientes and ts >= pendientes[0][0]:
                _o, nombre = pendientes.pop(0)
                corto = eid.split("__")[-1].replace("/", "_")
                ruta = SALIDA / f"cotidiano_{corto}_{nombre}.jpg"
                cv2.imwrite(str(ruta), imagen)
                print(f"{eid} {nombre}: {ruta.name}", flush=True)
            if not pendientes:
                break
    (SALIDA / "cotidianos15_meta.json").write_text(
        json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
