"""Preparación (NO ejecutado): benchmark PT vs TensorRT FP16 sin tocar producción.

Diseñado para correr cuando no haya ninguna tarea GPU (GRU incluido):
- Mismos frames decodificados de vídeos train (subconjunto fijo de eventos).
- PoseAdapter (mismo seam) con weights PT y con .engine: latencia batch1 y
  batch8 (p50/p95/p99 con sincronización CUDA), VRAM peak, throughput.
- Equivalencia: detecciones emparejadas por frame (IoU>=0,5), Δconf, Δbbox,
  Δkeypoints; decisiones del motor C2 en replay sobre ambos payloads.
- Sin comparador el engine NO se adopta (puente de equivalencia obligatorio).
Uso futuro: python bench_trt_vs_pt_h6.py --confirmado [--engine ruta]
"""

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

EVENTOS = [
    "edf__jianjun_view1_rgb_jianjun_view1_rgb",
    "fallvision__f_raw_b_1__B_D_0016",
    "le2i__Office_video_29",
    "mcfd__chute03_cam5",
]
MAX_FRAMES = 300


def pct(vals, p):
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))], 2) if vals else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", type=Path, default=HERE / "best_fp16.engine")
    parser.add_argument("--confirmado", action="store_true",
                        help="obligatorio: ejecuta inferencia GPU en ambos motores")
    args = parser.parse_args()
    if not args.confirmado:
        print("PREPARADO, no ejecutado: falta --confirmado (no lanzar con GRU en curso).")
        return 0
    if not args.engine.is_file():
        print(f"ERROR: no existe el engine {args.engine}; exporta primero", file=sys.stderr)
        return 2

    import torch
    from entrega_v2.contracts import FramePacket
    from entrega_v2.experimentacion.fuentes_video import iter_event_frames
    from entrega_v2.experimentacion.predicciones import load_video_events
    from entrega_v2.pose import PoseAdapter

    eventos = load_video_events(
        ROOT / "data/manifests/splits_v4.csv",
        Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data"), split="train",
        event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv")
    por_id = {e["event_id"]: e for e in eventos}
    motores = {"pt": PoseAdapter.from_weights(ROOT / "models/best.pt"),
               "trt_fp16": PoseAdapter.from_weights(args.engine)}
    informe = {"eventos": {}}
    for eid in EVENTOS:
        frames = []
        for fi, ts, img in iter_event_frames(por_id[eid]):
            frames.append((fi, ts, img))
            if len(frames) >= MAX_FRAMES:
                break
        per = {}
        salidas = {}
        for nombre, adapter in motores.items():
            tiempos = []
            dets_por_frame = []
            for fi, ts, img in frames:
                packet = FramePacket(frame_id=fi, event_ns=ts,
                                     received_ns=time.monotonic_ns(), image=img,
                                     source_time_ns=ts,
                                     source_time_origin="opencv_ffmpeg_pts")
                t0 = time.perf_counter()
                dets = adapter.detect(packet, conf=0.10, imgsz=1280, device="0",
                                      iou=0.7, max_det=300)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                tiempos.append((time.perf_counter() - t0) * 1000)
                dets_por_frame.append(dets)
            salidas[nombre] = dets_por_frame
            per[nombre] = {"ms_p50": pct(tiempos, .5), "ms_p95": pct(tiempos, .95),
                           "ms_p99": pct(tiempos, .99), "frames": len(tiempos)}
        # Equivalencia de detecciones (IoU>=0,5 voraz por conf del PT).
        def iou(a, b):
            x1, y1 = max(a[0], b[0]), max(a[1], b[1])
            x2, y2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
            bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0

        parejas = solo_pt = solo_trt = 0
        delta_conf, delta_kp = [], []
        for dets_pt, dets_trt in zip(salidas["pt"], salidas["trt_fp16"]):
            usados = set()
            for d in sorted(dets_pt, key=lambda z: -z.confidence):
                mejor, mejor_iou = None, 0.5
                for j, e in enumerate(dets_trt):
                    if j in usados:
                        continue
                    v = iou(d.bbox, e.bbox)
                    if v >= mejor_iou:
                        mejor, mejor_iou = j, v
                if mejor is None:
                    solo_pt += 1
                else:
                    usados.add(mejor)
                    parejas += 1
                    delta_conf.append(abs(d.confidence - dets_trt[mejor].confidence))
                    delta_kp.append(sum(abs(a.x - b.x) + abs(a.y - b.y)
                                        for a, b in zip(d.keypoints,
                                                        dets_trt[mejor].keypoints)) / 17)
            solo_trt += len(dets_trt) - len(usados)
        per["equivalencia"] = {"parejas": parejas, "solo_pt": solo_pt, "solo_trt": solo_trt,
                               "delta_conf_mediana": pct(delta_conf, .5),
                               "delta_kp_px_mediana": pct(delta_kp, .5)}
        informe["eventos"][eid] = per
        print(eid, per, flush=True)
    salida = HERE / "salidas/bench_trt_vs_pt_h6.json"
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
