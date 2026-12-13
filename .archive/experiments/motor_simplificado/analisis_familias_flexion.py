"""Capacidad discriminante de la firma flexion (cadera+muslo) por familias.

Sobre cache15: prevalencia de firmas entre detecciones LYING por etiqueta
y en el frame de confirmacion del acumulativo dedup (TP y FP).
Firmas: hip<=135; hip<=135+muslo<=35; hip<=135+muslo<=35+rodilla>=150.
"""

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/h6_alta_frecuencia", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
import entrega_v2.reglas.motor_sombra  # noqa: E402,F401
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.clasificador_postura import Posture, classify_posture  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
H6 = ROOT / "experiments/h6_alta_frecuencia"
SALIDA = HERE / "salidas_analisis_familias.json"


def medias(result):
    def mean(attr):
        vals = [getattr(s, attr) for s in (result.features.left, result.features.right)
                if getattr(s, attr) is not None]
        return sum(vals) / len(vals) if vals else None
    return mean("hip_angle_deg"), mean("thigh_angle_deg"), mean("knee_angle_deg"), mean("trunk_angle_deg")


def firmas(hip, thigh, knee):
    return {
        "hip135": hip is not None and hip <= 135,
        "hip135_muslo35": hip is not None and hip <= 135 and thigh is not None and thigh <= 35,
        "firma_completa": (
            hip is not None and hip <= 135 and thigh is not None and thigh <= 35
            and knee is not None and knee >= 150
        ),
    }


def main() -> int:
    inicio = time.perf_counter()
    labels = {}
    with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            labels[fila["event_id"]] = fila["label"]
    fuentes = rh.cargar(H6 / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(labels))
    posture = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json").posture
    settings = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json")
    conteo = Counter()
    confirmaciones = Counter()
    for eid, label in labels.items():
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        engine = ShadowRuleEngine(settings=settings)
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            por_track = {tr.track_id: tr for tr in upd.tracks}
            for det in dets:
                res = classify_posture(det, settings=posture)
                if res.posture is not Posture.LYING:
                    continue
                hip, thigh, knee, _trunk = medias(res)
                for nombre, activo in firmas(hip, thigh, knee).items():
                    conteo[(label, nombre, "si" if activo else "no")] += 1
            for tr in upd.tracks:
                if tr.fall.event is not None:
                    if tr.raw_posture is not None:
                        hip, thigh, knee, _t = medias(tr.raw_posture)
                        tipo = "TP" if label == "fall" else ("FP" if label == "not_fallen" else "mixed")
                        for nombre, activo in firmas(hip, thigh, knee).items():
                            confirmaciones[(tipo, nombre, "si" if activo else "no")] += 1
    informe = {"lying_detecciones": {}, "confirmaciones_dedup": {}}
    for (label, nombre, valor), n in sorted(conteo.items()):
        informe["lying_detecciones"].setdefault(f"{label}|{nombre}", {})[valor] = n
    for (tipo, nombre, valor), n in sorted(confirmaciones.items()):
        informe["confirmaciones_dedup"].setdefault(f"{tipo}|{nombre}", {})[valor] = n
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
