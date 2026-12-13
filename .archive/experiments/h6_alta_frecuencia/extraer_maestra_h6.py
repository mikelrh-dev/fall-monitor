"""H6.2/H6.3: extracción de la caché maestra ≤30 FPS reales (direct-video).

Reutiliza la infraestructura existente sin modificarla: load_video_events
(resolvedor+allowlist), iter_event_frames (PTS reales / URFall ZIP+CSV),
sampled_frames (rejilla causal 30 FPS sin interpolar), PoseAdapter y
write_prediction_event (header/footer, fsync, resume idempotente).

La identidad de caché se calcula con el manifiesto COMPLETO de 670 aunque se
procese el subconjunto piloto: los payloads del piloto se reutilizan en el
full si la configuración no cambia. Sin JPG nuevos; no se toca producción.

Uso: python extraer_maestra_h6.py [--seleccion piloto|full] [--max-eventos N]
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.contracts import FramePacket  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import (  # noqa: E402
    iter_event_frames, source_files_sha256, urfall_source_coverage)
from entrega_v2.experimentacion.prediction_cache import write_prediction_event  # noqa: E402
from entrega_v2.experimentacion.predicciones import (  # noqa: E402
    InferenceSettings, cache_identity, load_video_events,
    manifest_events_sha256, sampled_frames, sha256_file)
from entrega_v2.pose import PoseAdapter  # noqa: E402

VIDEO_ROOT = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
PESO_ESPERADO = "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"
CACHE_ROOT = HERE / "cache_maestra"
SALIDAS = HERE / "salidas"


def cargar_congelados():
    eventos = load_video_events(
        ROOT / "data/manifests/splits_v4.csv", VIDEO_ROOT, split="train",
        event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv")
    frozen = set()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            frozen.add(fila["event_id"])
    congelados = [e for e in eventos if e["event_id"] in frozen]
    assert len(congelados) == 670, len(congelados)
    assert all(e["video_path"] is not None for e in congelados)
    return congelados


def ids_piloto():
    with (HERE / "manifest_piloto48.csv").open(encoding="utf-8") as fh:
        return [fila["event_id"] for fila in csv.DictReader(fh)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seleccion", choices=("piloto", "full"), default="piloto")
    parser.add_argument("--max-eventos", type=int, default=None)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    peso = ROOT / "models/best.pt"
    sha_peso = sha256_file(str(peso))
    if sha_peso != PESO_ESPERADO:
        print(f"ERROR: hash de best.pt {sha_peso} != esperado; se detiene", file=sys.stderr)
        return 2

    settings = InferenceSettings(
        weights_sha256=sha_peso, imgsz=1280, sample_fps=30.0, confidence=0.10,
        iou=0.7, device="0", max_det=300, batch_size=args.batch,
        input_mode="direct-video")
    congelados = cargar_congelados()
    cache_id = cache_identity(settings, manifest_sha256=manifest_events_sha256(congelados))
    por_id = {e["event_id"]: e for e in congelados}
    ids = ids_piloto() if args.seleccion == "piloto" else [e["event_id"] for e in congelados]
    if args.seleccion == "piloto":
        assert len(ids) == 48 and all(i in por_id for i in ids)
    if args.max_eventos:
        ids = ids[:args.max_eventos]
    print(f"cache_id={cache_id} seleccion={args.seleccion} n={len(ids)}", flush=True)

    SALIDAS.mkdir(parents=True, exist_ok=True)
    log_path = SALIDAS / f"tiempos_{args.seleccion}.jsonl"
    adapter = PoseAdapter.from_weights(peso)

    import torch
    for evento_id in ids:
        event = dict(por_id[evento_id])
        t0 = time.perf_counter()
        tiempos = {"decode_s": 0.0, "infer_s": 0.0, "frames": 0, "dets": 0,
                   "ts_primero": None, "ts_ultimo": None}

        def frames_gen(event=event, tiempos=tiempos):
            fuente = sampled_frames(iter_event_frames(event), sample_fps=30.0)
            while batch := list(islice(fuente, args.batch)):
                packets = []
                for frame_index, timestamp_ns, image in batch:
                    packets.append(FramePacket(
                        frame_id=frame_index, event_ns=timestamp_ns,
                        received_ns=time.monotonic_ns(), image=image,
                        source_time_ns=timestamp_ns,
                        source_time_origin=("opencv_ffmpeg_pts"
                                            if event["source_type"] == "video"
                                            else "urfall_timestamp_csv")))
                antes = time.perf_counter()
                predicciones = adapter.detect_batch(
                    packets, conf=settings.confidence, imgsz=settings.imgsz,
                    device=settings.device, iou=settings.iou,
                    max_det=settings.max_det)
                tiempos["infer_s"] += time.perf_counter() - antes
                for (frame_index, timestamp_ns, _), detecciones in zip(batch, predicciones):
                    tiempos["frames"] += 1
                    tiempos["dets"] += len(detecciones)
                    if tiempos["ts_primero"] is None:
                        tiempos["ts_primero"] = timestamp_ns
                    tiempos["ts_ultimo"] = timestamp_ns
                    yield frame_index, timestamp_ns, detecciones

        source_sha256 = source_files_sha256(event)
        if event["source_type"] == "urfall_zip_sequence":
            event["source_coverage"] = urfall_source_coverage(event)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        resultado = write_prediction_event(
            cache_root=CACHE_ROOT, cache_id=cache_id, event=event,
            source_sha256=source_sha256, settings=asdict(settings),
            frames=frames_gen())
        pared = time.perf_counter() - t0
        span_s = ((tiempos["ts_ultimo"] - tiempos["ts_primero"]) / 1e9
                  if tiempos["frames"] > 1 else 0.0)
        registro = {
            "event_id": evento_id, "frame_count": resultado["frame_count"],
            "reused": resultado["reused"], "wall_s": round(pared, 2),
            "infer_s_aprox": round(tiempos["infer_s"], 2),
            "escritura_y_resto_s_aprox": round(pared - tiempos["infer_s"], 2),
            "detecciones": tiempos["dets"], "span_s": round(span_s, 2),
            "fps_efectivo": round(tiempos["frames"] / span_s, 2) if span_s > 0 else None,
            "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1)
                            if torch.cuda.is_available() else None,
        }
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(registro, sort_keys=True) + "\n")
        print(f"{evento_id}: {registro['frame_count']} frames "
              f"{'(reutilizada)' if registro['reused'] else ''} "
              f"wall={registro['wall_s']}s infer={registro['infer_s_aprox']}s "
              f"fps_eff={registro['fps_efectivo']}", flush=True)
    print(f"cache_id={cache_id}\ncache_root={CACHE_ROOT / cache_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
