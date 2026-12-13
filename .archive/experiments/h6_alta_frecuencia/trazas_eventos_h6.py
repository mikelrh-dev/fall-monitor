"""Trazas por track de Fall_07 / ADL_04 / ADL_01 @15 (diagnóstico visual).

Reproduce con el motor real (settings del visor + ratio del perfil) sobre la
caché derivada a 15 FPS y registra por track: bbox/confianza/calidad de
keypoints, posturas raw/estabilizadas con motivos, y eventos de caída.
Para ADL_04 añade los ángulos por lado (rasgos_pose) en frames muestreados
sentados. Solo lectura de caché; sin inferencia.
"""

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from dataclasses import replace  # noqa: E402
from entrega_v2.reglas.rasgos_pose import extract_pose_features  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
EVENTOS = [
    "gmdcsa24__Subject_1_Fall_07",
    "gmdcsa24__Subject_1_ADL_04",
    "gmdcsa24__Subject_1_ADL_01",
]
SALIDA = HERE / "salidas/trazas_eventos_h6.json"


def calidad(det):
    confs = [kp.confidence for kp in det.keypoints]
    return {"conf_media": round(statistics.fmean(confs), 3) if confs else 0.0,
            "conf_min": round(min(confs), 3) if confs else 0.0,
            "frac_ge_05": round(sum(1 for c in confs if c >= 0.5) / len(confs), 3) if confs else 0.0}


def main() -> int:
    desde = {}
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(EVENTOS))
    visor = ab.variantes()["aggr2_visor"]
    perfiles = {
        "h6_equilibrado": replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3)),
        "c2": visor,
    }
    informe = {}
    for nombre_perfil, settings in perfiles.items():
        informe[nombre_perfil] = {}
        for eid in EVENTOS:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, None, 0.0)
            tracks = {}
            eventos = []
            frames_detalle = []
            engine = __import__("entrega_v2.reglas.motor_sombra", fromlist=["ShadowRuleEngine"]).ShadowRuleEngine(settings=settings)
            for i, (ts, dets) in enumerate(zip(evento["timestamps"], evento["detecciones"])):
                upd = engine.update(dets, event_ns=ts, session_id=eid)
                for tr in upd.tracks:
                    t = tracks.setdefault(tr.track_id, {
                        "frames": 0, "posturas_raw": Counter(), "posturas_est": Counter(),
                        "motivos_raw": Counter(), "confs": [], "areas": [], "calidades": [],
                        "confirmaciones": [], "primera_ts": ts, "ultima_ts": ts})
                    t["frames"] += 1
                    t["ultima_ts"] = ts
                    t["posturas_raw"][tr.raw_posture.posture.value if tr.raw_posture else "NONE"] += 1
                    t["posturas_est"][tr.stabilized_posture.posture.value] += 1
                    if tr.raw_posture is not None and tr.raw_posture.reason:
                        t["motivos_raw"][tr.raw_posture.reason] += 1
                    t["confs"].append(round(tr.detection.confidence, 3))
                    x1, y1, x2, y2 = tr.detection.bbox
                    t["areas"].append(round((x2 - x1) * (y2 - y1)))
                    t["calidades"].append(calidad(tr.detection))
                    if tr.fall.event is not None:
                        traza = tr.fall.candidate_trace
                        eventos.append({"ts": ts, "track": tr.track_id,
                                        "fuente": traza.activation_source if traza else None,
                                        "descent_ratio": traza.descent_ratio if traza else None})
                        t["confirmaciones"].append(ts)
                if eid.endswith("ADL_04") and nombre_perfil == "h6_equilibrado" and i % 15 == 0 and dets:
                    fila = {"frame": i, "ts": ts, "dets": []}
                    for det in dets:
                        f = extract_pose_features(det, confidence_threshold=0.15)
                        fila["dets"].append({
                            "bbox": [round(v) for v in det.bbox],
                            "conf": round(det.confidence, 3),
                            "calidad": calidad(det),
                            "izq": {"tronco": f.left.trunk_angle_deg,
                                    "cadera": f.left.hip_angle_deg,
                                    "rodilla": f.left.knee_angle_deg,
                                    "muslo": f.left.thigh_angle_deg},
                            "der": {"tronco": f.right.trunk_angle_deg,
                                    "cadera": f.right.hip_angle_deg,
                                    "rodilla": f.right.knee_angle_deg,
                                    "muslo": f.right.thigh_angle_deg},
                        })
                    frames_detalle.append(fila)
            resumen_tracks = {}
            for tid, t in tracks.items():
                resumen_tracks[str(tid)] = {
                    "frames": t["frames"], "primera_s": round(t["primera_ts"] / 1e9, 2),
                    "ultima_s": round(t["ultima_ts"] / 1e9, 2),
                    "posturas_raw": dict(t["posturas_raw"]),
                    "posturas_est": dict(t["posturas_est"]),
                    "motivos_raw_top": t["motivos_raw"].most_common(3),
                    "conf_mediana": round(statistics.median(t["confs"]), 3) if t["confs"] else None,
                    "area_mediana": round(statistics.median(t["areas"])) if t["areas"] else None,
                    "frac_ge05_mediana": round(statistics.median(
                        [c["frac_ge_05"] for c in t["calidades"]]), 3) if t["calidades"] else None,
                    "n_confirmaciones": len(t["confirmaciones"]),
                }
            informe[nombre_perfil][eid] = {
                "eventos": eventos, "tracks": resumen_tracks,
                "frames_detalle_muestreados": frames_detalle,
            }
            print(f"{nombre_perfil} {eid}: eventos={eventos}", flush=True)
            for tid, rt in resumen_tracks.items():
                print(f"  track {tid}: frames={rt['frames']} raw={rt['posturas_raw']} "
                      f"est={rt['posturas_est']} conf={rt['conf_mediana']} "
                      f"area={rt['area_mediana']} frac05={rt['frac_ge05_mediana']} "
                      f"conf_i={rt['n_confirmaciones']}", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
