"""Graba una sesión sincronizada (detecciones + timestamps) para replay.

Formato JSONL reutilizando las claves de la caché de predicciones:
primera línea cabecera (perfil, imgsz, conf, dispositivo, SHA256 de pesos,
fuente, fps objetivo) y una línea por frame seleccionado con
`frame_index`, `timestamp_ns` (captura/fuente), `received_ns` (proceso,
`monotonic_ns` al detectar), `descartados` desde el frame anterior y
`detections` (`bbox_xyxy`, `confidence`, `keypoints` [x, y, confianza]).
La selección de frames usa la misma rejilla `_MuestreadorVideo` del visor
web: ningún frame inventado, los huecos quedan como huecos contados.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
for _ruta in (RAIZ_ENTREGA / "src", RAIZ_ENTREGA / "scripts"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))

import cv2  # noqa: E402

from fallmonitor.contracts import Detection, FramePacket, Keypoint  # noqa: E402
from fallmonitor.pose import PoseAdapter  # noqa: E402
from probar_web import _MuestreadorVideo  # noqa: E402


def deteccion_a_dict(deteccion: Detection) -> dict:
    return {
        "bbox_xyxy": [float(v) for v in deteccion.bbox],
        "confidence": float(deteccion.confidence),
        "keypoints": [[float(k.x), float(k.y), float(k.confidence)] for k in deteccion.keypoints],
    }


def deteccion_desde_dict(datos: dict) -> Detection:
    return Detection(
        bbox=tuple(float(v) for v in datos["bbox_xyxy"]),
        confidence=float(datos["confidence"]),
        keypoints=tuple(
            Keypoint(x=float(p[0]), y=float(p[1]), confidence=float(p[2]))
            for p in datos["keypoints"]
        ),
    )


def _normalizar_frame(item):
    if len(item) == 2:
        ts_ns, dets = item
        return ts_ns, ts_ns, 0, dets
    ts_ns, received_ns, descartados, dets = item
    return ts_ns, received_ns, int(descartados), dets


def escribir_sesion(salida, cabecera, frames) -> None:
    salida = Path(salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(cabecera, ensure_ascii=False) + "\n")
        for indice, item in enumerate(frames):
            ts_ns, received_ns, descartados, dets = _normalizar_frame(item)
            registro = {
                "frame_index": indice,
                "timestamp_ns": int(ts_ns),
                "received_ns": int(received_ns),
                "descartados": int(descartados),
                "detections": [deteccion_a_dict(d) for d in dets],
            }
            fh.write(json.dumps(registro, ensure_ascii=False) + "\n")


def _sha256(ruta) -> str | None:
    if not ruta:
        return None
    ruta = Path(ruta)
    if not ruta.is_file():
        return None
    h = hashlib.sha256()
    with ruta.open("rb") as fh:
        for bloque in iter(lambda: fh.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def grabar_video(
    fuente,
    salida,
    *,
    adaptador,
    perfil="motor_simple_v1",
    imgsz=1280,
    conf=0.10,
    dispositivo="cuda",
    fps_objetivo=15.0,
    pesos=None,
    max_seleccionados=None,
) -> dict:
    """Graba `fuente` (fichero, índice de cámara o URL) a un JSONL de sesión."""
    es_fichero = isinstance(fuente, (str, Path)) and Path(fuente).is_file()
    captura = cv2.VideoCapture(str(fuente) if es_fichero else fuente)
    if not captura.isOpened():
        raise RuntimeError(f"no se pudo abrir la fuente: {fuente}")
    fps_native = captura.get(cv2.CAP_PROP_FPS) or 25.0
    if not (0 < fps_native <= 240):
        fps_native = 25.0
    selector = _MuestreadorVideo(fps_video=fps_native, fps_objetivo=float(fps_objetivo or 15.0))

    frames = []
    leidos = 0
    descartados_total = 0
    pendientes = 0
    indice = 0
    try:
        while True:
            if max_seleccionados is not None and len(frames) >= max_seleccionados:
                break
            ok, frame = captura.read()
            if not ok or frame is None:
                break
            leidos += 1
            ts_ns = int(indice / fps_native * 1e9) if es_fichero else time.monotonic_ns()
            indice += 1
            seleccionado, ts_sel = selector.considerar(ts_ns / 1e6)
            if not seleccionado:
                pendientes += 1
                continue
            paquete = FramePacket(
                frame_id=len(frames),
                event_ns=int(ts_sel),
                received_ns=time.monotonic_ns(),
                image=frame,
            )
            dets = adaptador.detect(paquete, conf=conf, imgsz=imgsz, device=dispositivo)
            frames.append((int(ts_sel), paquete.received_ns, pendientes, tuple(dets)))
            descartados_total += pendientes
            pendientes = 0
    finally:
        captura.release()
    descartados_total += pendientes

    cabecera = {
        "tipo": "cabecera_sesion",
        "version": 1,
        "perfil": perfil,
        "imgsz": int(imgsz),
        "conf": float(conf),
        "dispositivo": dispositivo,
        "pesos_sha256": _sha256(pesos),
        "fuente": str(fuente),
        "fps_objetivo": float(fps_objetivo),
        "fps_nativo": float(fps_native),
    }
    escribir_sesion(salida, cabecera, frames)
    return {
        "frames_leidos": leidos,
        "frames_seleccionados": len(frames),
        "descartados_total": descartados_total,
        "salida": str(salida),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Graba una sesión sincronizada para replay.")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--video", type=Path)
    grupo.add_argument("--indice", type=int)
    grupo.add_argument("--url")
    parser.add_argument("--salida", type=Path, required=True)
    parser.add_argument("--pesos", type=Path, default=RAIZ_ENTREGA / "models" / "best.pt")
    parser.add_argument("--perfil", default="motor_simple_v1")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.10)
    parser.add_argument("--dispositivo", default="cuda")
    parser.add_argument("--fps-objetivo", type=float, default=15.0)
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    fuente = args.video if args.video is not None else (args.indice if args.indice is not None else args.url)
    adaptador = PoseAdapter.from_weights(args.pesos)
    resumen = grabar_video(
        fuente,
        args.salida,
        adaptador=adaptador,
        perfil=args.perfil,
        imgsz=args.imgsz,
        conf=args.conf,
        dispositivo=args.dispositivo,
        fps_objetivo=args.fps_objetivo,
        pesos=args.pesos,
        max_seleccionados=args.max_frames,
    )
    print(json.dumps(resumen, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
