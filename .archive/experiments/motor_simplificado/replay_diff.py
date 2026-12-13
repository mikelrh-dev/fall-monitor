"""Replay cache15 completo con un src dado: escribe eid,predicho,n_eventos por evento.

Uso: python replay_diff.py <ruta_src> <salida.csv>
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
import replay_h6 as rh  # noqa: E402
for nombre in [m for m in sys.modules if m == "entrega_v2" or m.startswith("entrega_v2.")]:
    del sys.modules[nombre]
for p in list(sys.path):
    if p.endswith("src") and "fall-monitor-simplificado" not in p and p != sys.argv[1]:
        sys.path.remove(p)
sys.path.insert(0, sys.argv[1])
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

labels = {}
with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        labels[fila["event_id"]] = fila["label"]
ids = list(labels)
settings = load_shadow_rule_settings(ROOT / "configs/motor_simple_v1_experimental.json")
fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
salida = Path(sys.argv[2])
with salida.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["event_id", "label", "predicho", "n_eventos"])
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = SimpleRuleEngine(settings=settings)
        n = 0
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            n += sum(1 for tr in upd.tracks if tr.fall.event is not None)
        w.writerow([eid, labels[eid], int(n > 0), n])
print("escrito", salida)
