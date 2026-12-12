"""Sonda replay: trazas de candidata (fuente/descenso/velocidad) en eventos clave.

Uso: python sonda_recumbente.py <ruta_src>   (src del motor a sondar)
Cache15 y manifiesto se leen del worktree simplificado (solo lectura).
"""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
H6 = ROOT / "experiments/h6_alta_frecuencia"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
for p in (H6, ROOT / "scripts"):
    sys.path.insert(0, str(p))
sys.path.insert(0, sys.argv[1])  # src del motor sondado manda
import replay_h6 as rh  # noqa: E402
# replay_h6 antepone el src del worktree y puede cargar entrega_v2 desde
# alli: se purga el paquete para que mande el src del motor sondado.
for nombre in [m for m in sys.modules if m == "entrega_v2" or m.startswith("entrega_v2.")]:
    del sys.modules[nombre]
for p in list(sys.path):
    if "fall-monitor-simplificado" in p and p.endswith("src"):
        sys.path.remove(p)
sys.path.insert(0, sys.argv[1])
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

STEMS = ["B_N_121", "B_D_0008", "B_D_0021", "S_N_107", "S_M_03", "chute05",
         "Office_video_8", "ADL_06", "B_D_0007", "B_N_192", "B_N_194",
         "B_M_104", "B_M_109", "B_M_118", "B_M_119", "B_N_117", "B_N_120",
         "B_N_129", "B_N_130", "Office_video_16", "chute15_cam1",
         "adl-22", "adl-23", "adl-38", "Office_video_15", "chute10_cam8"]

labels = {}
with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        labels[fila["event_id"]] = fila["label"]
ids = [e for e in labels if any(s in e for s in STEMS)]
print(f"eventos sondados: {len(ids)}")
settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
for eid in sorted(ids):
    header, frames = fuentes[eid]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = SimpleRuleEngine(settings=settings)
    lineas = []
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=eid)
        for tr in upd.tracks:
            if tr.fall.event is not None:
                ct = tr.fall.candidate_trace
                if ct is not None:
                    lineas.append(
                        f"trk{tr.track_id} t={ts/1e9:.2f} src={ct.activation_source} "
                        f"desc={ct.descent_ratio} vel={ct.shoulder_speed_ratio} "
                        f"onset_dt={(ts-ct.onset_ns)/1e9 if ct.onset_ns else None}")
                else:
                    lineas.append(f"trk{tr.track_id} t={ts/1e9:.2f} sin_trace")
    print(f"{labels[eid]:10s} {eid} n={len(lineas)}")
    for l in lineas:
        print(f"   {l}")
