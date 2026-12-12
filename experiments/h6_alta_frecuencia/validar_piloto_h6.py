"""H6.2: validación estricta del piloto + proyección de coste del full.

Lee la caché maestra con el lector estricto del contrato (header/footer,
índices/timestamps estrictamente crecientes) y comprueba cobertura contra
manifest_piloto48.csv, finitud de bbox/keypoints y estadísticas de dt.
Escribe salidas/validacion_piloto.json.
"""

import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402

CACHE_ID = "0ce6e8d9346355031352fdbf496e7a4713a56f5e12d7d9d6987217cd43bb2254"
CACHE_DIR = HERE / "cache_maestra" / CACHE_ID / "train"


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))], 4)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", choices=("piloto", "full"), default="piloto")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--cache-id", default=CACHE_ID)
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir) if args.cache_dir else CACHE_DIR
    cache_id = args.cache_id
    man = HERE / ("manifest_piloto48.csv" if args.ids == "piloto" else "manifest_train670.csv")
    esperados = []
    with man.open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            esperados.append(fila["event_id"])

    tiempos = {}
    tpath = HERE / "salidas" / ("tiempos_piloto.jsonl" if args.ids == "piloto" else "tiempos_full.jsonl")
    if tpath.is_file():
        for linea in tpath.read_text(encoding="utf-8").splitlines():
            reg = json.loads(linea)
            if reg.get("infer_s_aprox", 0) > 0:
                tiempos[reg["event_id"]] = reg

    presentes = {}
    detalle = []
    errores = []
    for ruta in sorted(cache_dir.rglob("*.jsonl")):
        if ruta.name.endswith(".partial"):
            errores.append(f"partial sin completar: {ruta.name}")
            continue
        try:
            header, frames = _read_event_cache(ruta, cache_id=cache_id, split="train")
        except Exception as error:  # se registra, no se oculta
            errores.append(f"{ruta.stem}: {type(error).__name__}: {error}")
            continue
        eid = str(header["event_id"])
        presentes[eid] = ruta
        ts = [int(f["timestamp_ns"]) for f in frames]
        idx = [int(f["frame_index"]) for f in frames]
        dts_ms = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
        dets = 0
        finitos = True
        frames_sin_det = 0
        for f in frames:
            ds = f.get("detections") or []
            dets += len(ds)
            frames_sin_det += 0 if ds else 1
            for d in ds:
                vals = list(d["bbox_xyxy"]) + [c for punto in d["keypoints"] for c in punto]
                if len(d["keypoints"]) != 17 or not all(math.isfinite(v) for v in vals):
                    finitos = False
        span_s = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0.0
        detalle.append({
            "event_id": eid, "dataset": header.get("dataset"), "label": header.get("label"),
            "frames": len(frames), "detecciones": dets, "frames_sin_deteccion": frames_sin_det,
            "indices_unicos": len(set(idx)) == len(idx),
            "ts_unicos": len(set(ts)) == len(ts),
            "dt_ms_p5": pct(dts_ms, 0.05), "dt_ms_p50": pct(dts_ms, 0.5),
            "dt_ms_p95": pct(dts_ms, 0.95), "dt_ms_max": round(max(dts_ms), 2) if dts_ms else None,
            "huecos_gt_150ms": sum(1 for v in dts_ms if v > 150),
            "span_s": round(span_s, 2),
            "fps_efectivo_span": round(len(frames) / span_s, 2) if span_s > 0 else None,
            "finitos_17kp": finitos,
        })

    faltan = [e for e in esperados if e not in presentes]
    sobran = [e for e in presentes if e not in set(esperados)]
    total_frames = sum(d["frames"] for d in detalle)
    total_dets = sum(d["detecciones"] for d in detalle)
    wall = sum(r["wall_s"] for r in tiempos.values())
    infer = sum(r["infer_s_aprox"] for r in tiempos.values())
    bytes_cache = sum(p.stat().st_size for p in cache_dir.rglob("*.jsonl") if not p.name.endswith(".partial"))
    # Proyección full: 246091 frames estimados en H6.0 (inventario).
    frames_full_est = 246091
    ms_frame_piloto = 1000 * infer / max(1, sum(r["frame_count"] for r in tiempos.values()))
    informe = {
        "cache_id": cache_id, "ids_modo": args.ids, "esperados": len(esperados), "presentes": len(presentes),
        "faltan": faltan, "sobran": sobran, "errores": errores,
        "frames_totales": total_frames, "detecciones_totales": total_dets,
        "frames_sin_deteccion": sum(d["frames_sin_deteccion"] for d in detalle),
        "wall_s": round(wall, 1), "infer_s": round(infer, 1),
        "infer_ms_por_frame": round(ms_frame_piloto, 2),
        "bytes_cache": bytes_cache, "bytes_por_frame": round(bytes_cache / max(1, total_frames)),
        "proyeccion_full": {
            "frames_est": frames_full_est,
            "infer_min_est": round(frames_full_est * ms_frame_piloto / 1000 / 60, 1),
            "bytes_est_GB": round(frames_full_est * bytes_cache / max(1, total_frames) / 1e9, 2),
        },
        "detalle": detalle,
    }
    salida = HERE / "salidas" / f"validacion_{args.ids}_{cache_id[:8]}.json"
    salida.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"esperados={len(esperados)} presentes={len(presentes)} faltan={len(faltan)} sobran={len(sobran)} errores={len(errores)}")
    for e in errores[:10]:
        print(" ERROR:", e)
    print(f"frames={total_frames} dets={total_dets} sin_det={informe['frames_sin_deteccion']}")
    print(f"infer {informe['infer_ms_por_frame']} ms/frame | wall_total={informe['wall_s']}s")
    print(f"proyección full: {informe['proyeccion_full']}")
    altos = [d for d in detalle if (d["fps_efectivo_span"] or 0) > 31]
    print(f"eventos fps_efectivo_span>31: {len(altos)}")
    for d in altos:
        print(f"  {d['event_id']} frames={d['frames']} span={d['span_s']} fps={d['fps_efectivo_span']} dt_p50={d['dt_ms_p50']} dt_p5={d['dt_ms_p5']}")
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
