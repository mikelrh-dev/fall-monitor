"""Contraste visual acotado H6.6: fotogramas en confirmación@max de casos pareados.

Casos: TP con rec_original@max<=0,1 s y rec@8>=1 s o None (auditoria_h6_6 v1).
Se extraen frames del ORIGINAL (decodificación secuencial, sin ffmpeg) en
confirm-0,3s / +0,1s / +0,5s / +1,5s. Solo diagnóstico; no se etiquetan onset.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import cv2  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import iter_event_frames  # noqa: E402
from entrega_v2.experimentacion.predicciones import load_video_events  # noqa: E402

CASOS = [
    ("gmdcsa24__Subject_3_Fall_01", 272_166_667),
    ("gmdcsa24__Subject_1_Fall_01", 3_456_133_333),
    ("gmdcsa24__Subject_1_Fall_12", 3_008_400_000),
]
DESPLAZ = [(-300_000_000, "m03"), (100_000_000, "p01"), (500_000_000, "p05"), (1_500_000_000, "p15")]
SALIDA = HERE / "salidas/auditoria_h6_6"
SALIDA.mkdir(parents=True, exist_ok=True)

eventos = load_video_events(
    ROOT / "data/manifests/splits_v4.csv",
    Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data"), split="train",
    event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv")
por_id = {e["event_id"]: e for e in eventos}

for k, (eid, cts) in enumerate(CASOS, 1):
    event = por_id[eid]
    objetivos = [(max(0, cts + d), nombre) for d, nombre in DESPLAZ]
    pendientes = list(objetivos)
    for _fi, ts, imagen in iter_event_frames(event):
        while pendientes and ts >= pendientes[0][0]:
            _obj, nombre = pendientes.pop(0)
            ruta = SALIDA / f"caso{k}_{nombre}.jpg"
            cv2.imwrite(str(ruta), imagen)
            print(f"caso{k} {eid} {nombre}: ts={ts} -> {ruta.name}", flush=True)
        if not pendientes:
            break
print("hecho")
