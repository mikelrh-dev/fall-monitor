"""H6.9: latencia online batch=1 (decode + YOLO + motor) sin cámara.

Simulación con vídeos train locales: se decodifican frames nativos en orden
(index/PTS reales), inferencia pose batch1 (conf0,10, imgsz1280, CUDA) y
ShadowRuleEngine C2 por frame. Se distinguen tres cronómetros por frame:
decode (avance del iterador), inferencia (packet+detect) y motor; el total
end-to-end es la suma por frame de los tres (percentiles sobre esa serie).
Corregido tras auditoría: la primera versión empezaba a medir tras recibir
el frame y no incluía decode. Warmup fijo. Sin camara fisica ni escrituras.
"""

import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b"):
    sys.path.insert(0, str(p))

import torch  # noqa: E402
import ablacion as ab  # noqa: E402
from entrega_v2.contracts import FramePacket  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import iter_event_frames  # noqa: E402
from entrega_v2.experimentacion.predicciones import load_video_events, sha256_file  # noqa: E402
from entrega_v2.pose import PoseAdapter  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

EVENTOS = [
    "edf__jianjun_view1_rgb_jianjun_view1_rgb",
    "fallvision__f_raw_b_1__B_D_0016",
    "le2i__Office_video_29",
    "gmdcsa24__Subject_3_Fall_16",
    "mcfd__chute03_cam5",
]
MAX_FRAMES = 400
WARMUP = 25


def pct(vals, p):
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))], 2)


def main() -> int:
    assert sha256_file(str(ROOT / "models/best.pt")) == \
        "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"
    eventos = load_video_events(
        ROOT / "data/manifests/splits_v4.csv",
        Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data"), split="train",
        event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv")
    por_id = {e["event_id"]: e for e in eventos}
    adapter = PoseAdapter.from_weights(ROOT / "models/best.pt")
    settings = ab.variantes()["aggr2_visor"]

    informe = {"eventos": {}, "warmup_frames": WARMUP, "max_frames": MAX_FRAMES,
               "device": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"}
    todos_infer, todos_total = [], []
    for eid in EVENTOS:
        event = por_id[eid]
        engine = ShadowRuleEngine(settings=settings)
        t_dec, t_inf, t_eng, totales = [], [], [], []
        n = 0
        iterador = iter(iter_event_frames(event))
        while True:
            if n >= WARMUP + MAX_FRAMES:
                break
            # Decode real: tiempo de avance del iterador (correccion H6.9: el
            # cronometro NO debe empezar con el frame ya decodificado).
            t_it0 = time.perf_counter()
            try:
                frame_index, timestamp_ns, image = next(iterador)
            except StopIteration:
                break
            t_decode = time.perf_counter() - t_it0
            t0 = time.perf_counter()
            packet = FramePacket(
                frame_id=frame_index, event_ns=timestamp_ns,
                received_ns=time.monotonic_ns(), image=image,
                source_time_ns=timestamp_ns,
                source_time_origin=("opencv_ffmpeg_pts" if event["source_type"] == "video"
                                    else "urfall_timestamp_csv"))
            t1 = time.perf_counter()
            dets = adapter.detect(packet, conf=0.10, imgsz=1280, device="0",
                                  iou=0.7, max_det=300)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            engine.update(dets, event_ns=timestamp_ns, session_id=eid)
            t3 = time.perf_counter()
            if n >= WARMUP:
                t_dec.append(t_decode * 1000)
                t_inf.append((t2 - t1) * 1000)
                t_eng.append((t3 - t2) * 1000)
                # End-to-end por frame = decode + inferencia + motor (serie de
                # totales por frame; su percentil no es la suma de percentiles).
                totales.append((t_decode + (t2 - t1) + (t3 - t2)) * 1000)
            n += 1
        fila = {"frames_medidos": len(totales),
                "infer_ms": {"p50": pct(t_inf, .5), "p95": pct(t_inf, .95), "p99": pct(t_inf, .99)},
                "total_ms": {"p50": pct(totales, .5), "p95": pct(totales, .95), "p99": pct(totales, .99)},
                "decode_ms_p50": pct(t_dec, .5), "motor_ms_p50": pct(t_eng, .5),
                "detecciones_por_frame": None}
        informe["eventos"][eid] = fila
        todos_infer += t_inf
        todos_total += totales
        print(f"{eid}: n={fila['frames_medidos']} infer p50/p95/p99={fila['infer_ms']} "
              f"total={fila['total_ms']}", flush=True)
    informe["global"] = {
        "infer_ms": {"p50": pct(todos_infer, .5), "p95": pct(todos_infer, .95), "p99": pct(todos_infer, .99)},
        "total_ms": {"p50": pct(todos_total, .5), "p95": pct(todos_total, .95), "p99": pct(todos_total, .99)},
        "presupuesto_30fps_ms": 33.33, "presupuesto_25fps_ms": 40.0,
        "sostiene_30fps_p99": pct(todos_total, .99) <= 33.33,
        "sostiene_25fps_p99": pct(todos_total, .99) <= 40.0,
    }
    salida = HERE / "salidas/bench_batch1_h6.json"
    salida.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print("GLOBAL", informe["global"])
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
