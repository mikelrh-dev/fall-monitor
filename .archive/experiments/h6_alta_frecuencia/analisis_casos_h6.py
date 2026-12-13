"""Auditoría de casos: tracks fantasma, duplicados y variantes correctoras @15.

Sobre cache15 con base equilibrado (ratio0,3): registra por evento los tracks
confirmantes (calidad del track) para cuantificar puntos ciegos del binario
(confirmaciones fantasma/duplicadas), y mide dos variantes settings-only:
+eligibilidad de pose y +exigir cue de postura. Sin inferencia nueva.
"""

import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/analisis_casos_h6.json"
OBJETIVOS = [
    "gmdcsa24__Subject_1_Fall_07",
    "gmdcsa24__Subject_1_ADL_04",
    "gmdcsa24__Subject_1_ADL_01",
]


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn}


def main() -> int:
    import csv as _csv
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in _csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, None, 0.0))
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    base_eq = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))

    # 1) Tracks confirmantes por evento (base equilibrado).
    detalle_tracks = {}
    for evento in eventos:
        engine = ShadowRuleEngine(settings=base_eq)
        tracks = {}
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
            for tr in upd.tracks:
                t = tracks.setdefault(tr.track_id, {"confs": [], "boxes_conf": [],
                                                    "areas": [], "frac05": []})
                t["boxes_conf"].append(tr.detection.confidence)
                x1, y1, x2, y2 = tr.detection.bbox
                t["areas"].append((x2 - x1) * (y2 - y1))
                confs = [kp.confidence for kp in tr.detection.keypoints]
                t["frac05"].append(sum(1 for c in confs if c >= 0.5) / len(confs))
                if tr.fall.event is not None:
                    t["confs"].append(ts)
        resumen = {}
        for tid, t in tracks.items():
            if t["confs"]:
                resumen[tid] = {
                    "n_confirmaciones": len(t["confs"]),
                    "box_conf_mediana": round(statistics.median(t["boxes_conf"]), 3),
                    "area_mediana": round(statistics.median(t["areas"])),
                    "frac05_mediana": round(statistics.median(t["frac05"]), 3),
                }
        detalle_tracks[evento["event_id"]] = {
            "label": evento["label"], "tracks_confirmantes": resumen}

    multi_confirm = {e: d for e, d in detalle_tracks.items()
                     if len(d["tracks_confirmantes"]) > 1}
    fantasma = {e: d for e, d in detalle_tracks.items()
                if any(v["box_conf_mediana"] < 0.4 for v in d["tracks_confirmantes"].values())}
    episodios_por_evento = Counter(
        sum(v["n_confirmaciones"] for v in d["tracks_confirmantes"].values())
        for d in detalle_tracks.values())
    print(f"eventos con >1 track confirmante: {len(multi_confirm)}")
    print(f"eventos con track confirmante de baja conf (<0,4): {len(fantasma)}")
    print(f"confirmaciones por evento: {dict(sorted(episodios_por_evento.items()))}")

    # 2) Variantes settings-only sobre equilibrado.
    variantes = {
        "eq_base": base_eq,
        "eq+eligibilidad": replace(base_eq, tracking=replace(
            base_eq.tracking, pose_eligibility_enabled=True,
            minimum_body_keypoints=4)),
        "eq+require_cue": replace(base_eq, fall=replace(
            base_eq.fall, require_posture_cue=True)),
    }
    informe = {"detalle_tracks": detalle_tracks,
               "eventos_multi_track_confirmante": sorted(multi_confirm),
               "eventos_track_confirmante_baja_conf": sorted(fantasma),
               "confirmaciones_por_evento": {str(k): v for k, v in sorted(episodios_por_evento.items())},
               "variantes": {}}
    for nombre, settings in variantes.items():
        filas = []
        for evento in eventos:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"])})
        por_id = {f["event_id"]: f["predicted_any"] for f in filas}
        informe["variantes"][nombre] = {
            "metricas": metricas(filas),
            "objetivos": {o: por_id.get(o) for o in OBJETIVOS},
        }
        print(f"{nombre}: {informe['variantes'][nombre]}", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
