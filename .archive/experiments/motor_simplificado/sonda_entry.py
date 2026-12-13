"""Sonda entry: efecto de multi_track_min_hits (2 vs 8) en replay cache15.

Eventos con confirmacion de entrada en vivo (chute02/06) y TP de entrada
(fallvision/EDF). Se usa el src del worktree (incluye fix UNKNOWN-pause;
para entry el fix no deberia interferir, se anota si difiere).
"""

import csv
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "experiments/h6_alta_frecuencia"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
for p in (H6, ROOT / "scripts", ROOT / "src"):
    sys.path.insert(0, str(p))
import replay_h6 as rh  # noqa: E402
for nombre in [m for m in sys.modules if m == "entrega_v2" or m.startswith("entrega_v2.")]:
    del sys.modules[nombre]
for p in list(sys.path):
    if p.endswith("src") and "fall-monitor-simplificado" not in p:
        sys.path.remove(p)
sys.path.insert(0, str(ROOT / "src"))
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

IDS = [
    "mcfd__chute02_cam4", "mcfd__chute06_cam7", "mcfd__chute07_cam7",
    "fallvision__f_raw_b_1__B_D_0008_resized",
    "fallvision__f_raw_c_3__C_D_0026",
    "fallvision__f_raw_b_4__B_M_06", "fallvision__f_raw_b_4__B_M_119",
    "edf__songsong_view1_rgb", "edf__jinhui_view1_rgb",
    "le2i__Office_video_8", "le2i__Office_video_21",
    "gmdcsa24__Subject_1_ADL_06",
]
# ids reales en manifiesto: resolver por sufijo
labels = {}
with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        labels[fila["event_id"]] = fila["label"]
resueltos = []
for buscado in IDS:
    m = [e for e in labels if e.endswith(buscado) or buscado in e]
    resueltos.append(m[0] if m else buscado)
print("ids:", resueltos)

base = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(resueltos))
for conf_ms in (250,):
    settings = replace(base, fall=replace(base.fall, lying_confirmation_ns=conf_ms * 1_000_000))
    print(f"\n=== lying_confirmation={conf_ms}ms")
    for eid in resueltos:
        if eid not in fuentes:
            print(f"{eid} SIN_CACHE"); continue
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = SimpleRuleEngine(settings=settings)
        tiempos = []
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                if tr.fall.event is not None:
                    tiempos.append((round(ts / 1e9, 2), tr.track_id))
        print(f"{labels.get(eid, '?'):10s} {eid[-45:]} n={len(tiempos)} {tiempos}")
