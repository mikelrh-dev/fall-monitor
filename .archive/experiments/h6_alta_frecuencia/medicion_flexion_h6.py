"""Firma de flexionado (bent-over) entre detecciones LYING en cache15.

Por lado: firma flexionado = muslo <=35 (vertical), rodilla >=150 (recta),
cadera <=135 (flexionada). Mide prevalencia en detecciones que el
clasificador base marca LYING, por etiqueta, y los angulos por lado en
Office_video_23 alrededor de t=36s (confirmacion FP en vivo).
"""

import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.clasificador_postura import Posture, _classify_side  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.rasgos_pose import extract_pose_features  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
OFFICE23 = "le2i__Office_video_23"
SALIDA = HERE / "salidas/medicion_flexion_h6.json"


def es_flexionado(side, settings):
    if None in (side.thigh_angle_deg, side.knee_angle_deg, side.hip_angle_deg):
        return False
    return (side.thigh_angle_deg <= settings.standing_thigh_max_deg
            and side.knee_angle_deg >= settings.standing_knee_min_deg
            and side.hip_angle_deg <= settings.sitting_hip_max_deg)


def main() -> int:
    inicio = time.perf_counter()
    labels = {}
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            labels[fila["event_id"]] = fila["label"]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(labels))
    settings = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json").posture
    conteo = Counter()
    eventos_flexion_lying = Counter()
    office_muestras = []
    for eid, label in labels.items():
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        for fi, dets in enumerate(evento["detecciones"]):
            for det in dets:
                feats = extract_pose_features(
                    det, confidence_threshold=settings.keypoint_confidence_threshold)
                lados = (_classify_side(feats.left, feats.bbox_aspect_ratio, settings),
                         _classify_side(feats.right, feats.bbox_aspect_ratio, settings))
                resultados = [r for r in lados if r is not None and r is not Posture.UNKNOWN]
                if resultados and len(set(resultados)) == 1 and resultados[0] is Posture.LYING:
                    flex_izq = es_flexionado(feats.left, settings)
                    flex_der = es_flexionado(feats.right, settings)
                    conteo[(label, "lying_flexion_algun_lado" if (flex_izq or flex_der)
                            else "lying_sin_flexion")] += 1
                    if flex_izq or flex_der:
                        eventos_flexion_lying[eid] += 1
                    if eid == OFFICE23 and fi % 15 == 0:
                        def fmt(s):
                            vals = (s.trunk_angle_deg, s.hip_angle_deg,
                                    s.knee_angle_deg, s.thigh_angle_deg)
                            return "/".join("None" if v is None else f"{v:.0f}" for v in vals)
                        office_muestras.append({
                            "frame": fi, "t": round(evento["timestamps"][fi] / 1e9, 2),
                            "izq_T/C/R/M": fmt(feats.left), "der_T/C/R/M": fmt(feats.right),
                            "flex": [flex_izq, flex_der]})
    informe = {
        "conteo": {f"{k[0]}|{k[1]}": v for k, v in sorted(conteo.items())},
        "eventos_con_lying_flexionado": dict(eventos_flexion_lying.most_common(15)),
        "office23_muestras": office_muestras,
        "segundos": round(time.perf_counter() - inicio, 1),
    }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe["conteo"], indent=1))
    print("top eventos:", dict(list(informe["eventos_con_lying_flexionado"].items())[:8]))
    print(f"escrito {SALIDA} ({informe['segundos']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
