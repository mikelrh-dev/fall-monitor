"""Sonda grouping: efecto de aflojar duplicate_grouping en eventos duplicados (replay)."""

import csv
import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "experiments/h6_alta_frecuencia"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
for p in (H6, ROOT / "scripts"):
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
    "fallvision__f_raw_b_4__B_M_109", "fallvision__f_raw_b_4__B_M_118",
    "fallvision__nf_raw_b_1__B_N_129", "fallvision__nf_raw_b_1__B_N_130",
    "mcfd__chute15_cam1", "fallvision__f_raw_b_1__B_D_0007_resized",
    "le2i__Office_video_16", "edf__jinhui_view1_rgb_jinhui_view1_rgb",
    "mcfd__chute02_cam4", "gmdcsa24__Subject_1_Fall_07",
    "fallvision__f_raw_b_1__B_D_0008_resized", "le2i__Office_video_8",
    "fallvision__f_raw_b_1__B_D_0006_resized", "fallvision__f_raw_b_2__B_N_194_resized",
    "fallvision__nf_raw_b_1__B_N_117_resized", "fallvision__nf_raw_b_4__B_D_0008_resized",
    "urfall__adl-22",
]
labels = {}
with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        labels[fila["event_id"]] = fila["label"]
base = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(IDS))
VARIANTES = [
    ("base", {}),
    ("loose1", dict(duplicate_grouping_iou_min=0.20, duplicate_grouping_max_kp_dist=0.30,
                    duplicate_grouping_min_common=4)),
    ("loose2", dict(duplicate_grouping_iou_min=0.15, duplicate_grouping_max_kp_dist=0.40,
                    duplicate_grouping_min_common=3)),
    ("mid", dict(duplicate_grouping_iou_min=0.25, duplicate_grouping_max_kp_dist=0.20,
                 duplicate_grouping_min_common=6)),
]
for nombre_var, cambios in VARIANTES:
    settings = replace(base, tracking=replace(base.tracking, **cambios))
    print(f"\n=== {nombre_var} {cambios}")
    for eid in IDS:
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
        print(f"{labels.get(eid, '?'):10s} {eid[-42:]} n={len(tiempos)} {tiempos}")
