"""H6.2 puentes (no se presupone equivalencia):

A) Confianza: detecciones directas a conf=0,25 sobre los mismos frames de la
   maestra vs filtrado conf>=0,25 desde conf=0,10. Emparejamiento por frame
   (IoU>=0,5 voraz por confianza) + replay C2 de ambas condiciones.
A-source B) Fuente: maestra derivada a 8 FPS y filtrada >=0,25 vs caché JPG
   e66d en frames comunes (timestamp exacto) + replay C2 piloto en ambas.

Modo 'a' ejecuta inferencia nueva conf0,25 (solo piloto). Modo 'b' solo lee.
Salida: salidas/puentes_h6.json.
"""

import json
import statistics
import sys
import time
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b"):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402
from entrega_v2.contracts import FramePacket  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import iter_event_frames  # noqa: E402
from entrega_v2.experimentacion.predicciones import sampled_frames, sha256_file  # noqa: E402
from entrega_v2.pose import PoseAdapter  # noqa: E402

CACHE_ID = "0ce6e8d9346355031352fdbf496e7a4713a56f5e12d7d9d6987217cd43bb2254"
CACHE_DIR = HERE / "cache_maestra" / CACHE_ID / "train"
E66D_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
E66D_DIR = ROOT / "artifacts/prediction_cache" / E66D_ID / "train"
SALIDA = HERE / "salidas/puentes_h6.json"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0


def emparejar(lista_a, lista_b):
    """Voraz por confianza (a) descendente; devuelve (pares, sin_a, sin_b).

    Cada elemento: (bbox_xyxy, confidence, keypoints_o_None).
    """
    orden_a = sorted(range(len(lista_a)), key=lambda i: -lista_a[i][1])
    usados_b = set()
    pares = []
    sin_a = 0
    for i in orden_a:
        mejor, mejor_iou = None, 0.5
        for j, det_b in enumerate(lista_b):
            if j in usados_b:
                continue
            v = iou(lista_a[i][0], det_b[0])
            if v >= mejor_iou:
                mejor, mejor_iou = j, v
        if mejor is None:
            sin_a += 1
        else:
            usados_b.add(mejor)
            pares.append((lista_a[i], lista_b[mejor], mejor_iou))
    return pares, sin_a, len(lista_b) - len(usados_b)


def a_tuplas(records, conf_min=None):
    salida = []
    for d in records or []:
        if conf_min is not None and d["confidence"] < conf_min:
            continue
        salida.append((list(d["bbox_xyxy"]), float(d["confidence"]), d["keypoints"]))
    return salida


def leer_cache(cache_dir, cache_id, ids):
    eventos = {}
    for ruta in cache_dir.rglob("*.jsonl"):
        if ruta.name.endswith(".partial") or ruta.stem not in ids:
            continue
        header, frames = _read_event_cache(ruta, cache_id=cache_id, split="train")
        eventos[str(header["event_id"])] = (header, frames)
    return eventos


def replay_c2(ts_list, dets_por_frame, event_id="?", label=""):
    settings = ab.variantes()["aggr2_visor"]
    evento = {"event_id": event_id, "label": label,
              "timestamps": ts_list, "detecciones": dets_por_frame}
    return bool(ab.reproducir(evento, settings)["predicted_any"])


def puente_conf(piloto_ids, por_id):
    peso = ROOT / "models/best.pt"
    assert sha256_file(str(peso)) == "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"
    adapter = PoseAdapter.from_weights(peso)
    maestra = leer_cache(CACHE_DIR, CACHE_ID, set(piloto_ids))
    resumen = {"frames_comunes": 0, "dets_filtradas": 0, "dets_directas": 0,
               "parejas": 0, "sin_filtrada": 0, "sin_directa": 0,
               "frames_saturados_maxdet": 0, "delta_conf": [], "iou": [],
               "kp_absdiff": [], "discordantes_decision": [], "detalle_evento": {}}
    inicio = time.perf_counter()
    for eid in piloto_ids:
        event = dict(por_id[eid])
        header, frames_m = maestra[eid]
        por_indice_m = {int(f["frame_index"]): f for f in frames_m}
        fuente = sampled_frames(iter_event_frames(event), sample_fps=30.0)
        directas = {}
        while batch := list(islice(fuente, 8)):
            packets = [FramePacket(
                frame_id=fi, event_ns=ts, received_ns=time.monotonic_ns(), image=img,
                source_time_ns=ts,
                source_time_origin=("opencv_ffmpeg_pts" if event["source_type"] == "video"
                                    else "urfall_timestamp_csv"))
                for fi, ts, img in batch]
            preds = adapter.detect_batch(packets, conf=0.25, imgsz=1280, device="0",
                                         iou=0.7, max_det=300)
            for (fi, ts, _), dets in zip(batch, preds):
                directas[fi] = dets
        det_evento = {"frames": 0, "parejas": 0}
        ts_f, dets_f = [], []
        ts_d, dets_d = [], []
        for fi in sorted(set(por_indice_m) & set(directas)):
            det_evento["frames"] += 1
            resumen["frames_comunes"] += 1
            fim = por_indice_m[fi]
            lista_f = a_tuplas(fim.get("detections"), conf_min=0.25)
            lista_d = [(list(d.bbox), float(d.confidence),
                        [[p.x, p.y, p.confidence] for p in d.keypoints])
                       for d in directas[fi]]
            if len(lista_d) >= 300:
                resumen["frames_saturados_maxdet"] += 1
            pares, sin_f, sin_d = emparejar(lista_f, lista_d)
            resumen["dets_filtradas"] += len(lista_f)
            resumen["dets_directas"] += len(lista_d)
            resumen["parejas"] += len(pares)
            resumen["sin_filtrada"] += sin_f
            resumen["sin_directa"] += sin_d
            det_evento["parejas"] += len(pares)
            for fa, db, v in pares:
                resumen["iou"].append(v)
                resumen["delta_conf"].append(abs(fa[1] - db[1]))
                if fa[2] and db[2]:
                    resumen["kp_absdiff"].append(statistics.fmean(
                        abs(float(fa[2][k][c]) - float(db[2][k][c]))
                        for k in range(17) for c in (0, 1)))
            ts_f.append(int(fim["timestamp_ns"]))
            dets_f.append(tuple(_detection_from_record(r) for r in (fim.get("detections") or [])
                                if r["confidence"] >= 0.25))
            ts_d.append(int(fim["timestamp_ns"]))
            dets_d.append(tuple(directas[fi]))
        pred_f = replay_c2(ts_f, dets_f, eid, str(header.get("label") or ""))
        pred_d = replay_c2(ts_d, dets_d, eid, str(header.get("label") or ""))
        det_evento["pred_filtrada"] = pred_f
        det_evento["pred_directa"] = pred_d
        resumen["detalle_evento"][eid] = det_evento
        if pred_f != pred_d:
            resumen["discordantes_decision"].append(
                {"event_id": eid, "label": header.get("label"),
                 "pred_filtrada": pred_f, "pred_directa": pred_d})
        print(f"A {eid}: frames={det_evento['frames']} parejas={det_evento['parejas']} "
              f"pred_filt={pred_f} pred_dir={pred_d}", flush=True)
    resumen["iou_mediana"] = round(statistics.median(resumen["iou"]), 4) if resumen["iou"] else None
    resumen["delta_conf_mediana"] = round(statistics.median(resumen["delta_conf"]), 4) if resumen["delta_conf"] else None
    resumen["kp_absdiff_mediana_px"] = round(statistics.median(resumen["kp_absdiff"]), 3) if resumen["kp_absdiff"] else None
    for k in ("delta_conf", "iou", "kp_absdiff"):
        resumen.pop(k, None)
    resumen["segundos"] = round(time.perf_counter() - inicio, 1)
    return resumen


def derivar_8fps(frames):
    """Selección de rejilla 8 FPS sobre registros (frame_index, timestamp_ns)."""
    elegidos = []
    next_sample = 0.0
    intervalo = 1_000_000_000 / 8.0
    for f in frames:
        ts = int(f["timestamp_ns"])
        if ts + 0.5 >= next_sample:
            elegidos.append(f)
            while next_sample <= ts:
                next_sample += intervalo
    return elegidos


def puente_fuente(piloto_ids):
    maestra = leer_cache(CACHE_DIR, CACHE_ID, set(piloto_ids))
    e66d = leer_cache(E66D_DIR, E66D_ID, set(piloto_ids))
    resumen = {"frames_e66d": 0, "frames_maestra8": 0, "comunes_exactos": 0,
               "dets_e66d": 0, "dets_maestra8_filt": 0, "parejas": 0,
               "sin_e66d": 0, "sin_maestra": 0, "discordantes_decision": [],
               "detalle_evento": {}}
    for eid in piloto_ids:
        if eid not in maestra or eid not in e66d:
            resumen["detalle_evento"][eid] = {"error": "ausente en una caché"}
            continue
        header_m, frames_m = maestra[eid]
        header_e, frames_e = e66d[eid]
        frames_m8 = derivar_8fps(frames_m)
        por_ts_m = {int(f["timestamp_ns"]): f for f in frames_m8}
        por_ts_e = {int(f["timestamp_ns"]): f for f in frames_e}
        comunes = sorted(set(por_ts_m) & set(por_ts_e))
        resumen["frames_e66d"] += len(frames_e)
        resumen["frames_maestra8"] += len(frames_m8)
        resumen["comunes_exactos"] += len(comunes)
        det_evento = {"frames_e66d": len(frames_e), "frames_m8": len(frames_m8),
                      "comunes": len(comunes), "parejas": 0}
        for ts in comunes:
            lista_e = a_tuplas(por_ts_e[ts].get("detections"))
            lista_m = a_tuplas(por_ts_m[ts].get("detections"), conf_min=0.25)
            pares, sin_e, sin_m = emparejar(lista_e, lista_m)
            resumen["dets_e66d"] += len(lista_e)
            resumen["dets_maestra8_filt"] += len(lista_m)
            resumen["parejas"] += len(pares)
            resumen["sin_e66d"] += sin_e
            resumen["sin_maestra"] += sin_m
            det_evento["parejas"] += len(pares)
        # Decisiones: replay C2 completo por fuente (no solo frames comunes).
        pred_e = replay_c2(
            [int(f["timestamp_ns"]) for f in frames_e],
            [tuple(_detection_from_record(r) for r in (f.get("detections") or []))
             for f in frames_e], eid, str(header_e.get("label") or ""))
        pred_m = replay_c2(
            [int(f["timestamp_ns"]) for f in frames_m8],
            [tuple(_detection_from_record(r) for r in (f.get("detections") or [])
                   if r["confidence"] >= 0.25) for f in frames_m8],
            eid, str(header_m.get("label") or ""))
        det_evento["pred_e66d_jpg"] = pred_e
        det_evento["pred_maestra8_filt"] = pred_m
        resumen["detalle_evento"][eid] = det_evento
        if pred_e != pred_m:
            resumen["discordantes_decision"].append(
                {"event_id": eid, "label": header_e.get("label"),
                 "pred_e66d_jpg": pred_e, "pred_maestra8_filt": pred_m})
        print(f"B {eid}: comunes={len(comunes)}/{len(frames_e)} "
              f"pred_jpg={pred_e} pred_maestra8={pred_m}", flush=True)
    return resumen


def main() -> int:
    import extraer_maestra_h6 as ex
    piloto_ids = ex.ids_piloto()
    congelados = ex.cargar_congelados()
    por_id = {e["event_id"]: e for e in congelados}
    salida = {}
    if SALIDA.is_file():
        salida = json.loads(SALIDA.read_text(encoding="utf-8"))
    if "--solo-b" not in sys.argv:
        print("== Puente A: conf directa 0,25 vs filtrada (piloto) ==", flush=True)
        salida["puente_conf"] = puente_conf(piloto_ids, por_id)
        SALIDA.parent.mkdir(parents=True, exist_ok=True)
        SALIDA.write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    print("== Puente B: fuente JPG e66d vs maestra@8 filtrada (piloto) ==", flush=True)
    salida["puente_fuente"] = puente_fuente(piloto_ids)
    SALIDA.write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
