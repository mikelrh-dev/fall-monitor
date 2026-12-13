"""Medición offline de variantes de «sentado» sobre cache15 (sin inferencia).

Reutiliza la extracción de rasgos una sola vez por detección y reaplica las
reglas por lado del clasificador real (_classify_side) con settings
alternativos:
- base:        tal cual (rodilla sentado <=135, conflicto abstiene)
- knee170:     sitting_knee_max_deg=170 (settings-only)
- knee170+wins: + SITTING gana el conflicto SITTING/STANDING (simulado)
- wins:        solo el desempate, rodilla <=135

Mide: distribución de posturas en ADL_04 por variante y transiciones
base->variante en los 670 (riesgo de regresión). No toca el motor.
"""

import csv
import json
import sys
import time
from collections import Counter
from dataclasses import replace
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
ADL04 = "gmdcsa24__Subject_1_ADL_04"
SALIDA = HERE / "salidas/medicion_sentado_h6.json"


def combinar(sides, sitting_wins):
    resultados = tuple(r for r in sides if r is not None and r is not Posture.UNKNOWN)
    if not resultados:
        return Posture.UNKNOWN
    if len(set(resultados)) != 1:
        if sitting_wins and set(resultados) == {Posture.STANDING, Posture.SITTING}:
            return Posture.SITTING
        return Posture.UNKNOWN
    return resultados[0]


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    base_posture = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json").posture
    variantes = {
        "base": (base_posture, False),
        "knee170": (replace(base_posture, sitting_knee_max_deg=170.0), False),
        "knee170_wins": (replace(base_posture, sitting_knee_max_deg=170.0), True),
        "wins": (base_posture, True),
    }
    dist_adl04 = {nombre: Counter() for nombre in variantes}
    transiciones = {nombre: Counter() for nombre in variantes if nombre != "base"}
    eventos_afectados = {nombre: set() for nombre in transiciones}
    total_dets = 0
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        for dets in evento["detecciones"]:
            for det in dets:
                total_dets += 1
                feats = extract_pose_features(
                    det, confidence_threshold=base_posture.keypoint_confidence_threshold)
                posturas = {}
                for nombre, (settings, wins) in variantes.items():
                    sides = (
                        _classify_side(feats.left, feats.bbox_aspect_ratio, settings),
                        _classify_side(feats.right, feats.bbox_aspect_ratio, settings),
                    )
                    posturas[nombre] = combinar(sides, wins)
                if eid == ADL04:
                    for nombre, postura in posturas.items():
                        dist_adl04[nombre][postura.value] += 1
                for nombre in transiciones:
                    if posturas[nombre] is not posturas["base"]:
                        transiciones[nombre][
                            f"{posturas['base'].value}->{posturas[nombre].value}"] += 1
                        eventos_afectados[nombre].add(eid)
    informe = {
        "detecciones_totales": total_dets,
        "distribucion_adl04": {n: dict(c) for n, c in dist_adl04.items()},
        "transiciones_desde_base": {n: dict(c) for n, c in transiciones.items()},
        "eventos_afectados": {n: len(s) for n, s in eventos_afectados.items()},
        "segundos": round(time.perf_counter() - inicio, 1),
    }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=1, ensure_ascii=False))
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
