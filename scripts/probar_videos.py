"""Prueba el modelo y el temporizador con vídeos locales en bucle.

Cada vídeo se reproduce una y otra vez (hasta que pulses 'q' o se alcance
`--vueltas`) y se muestra la pose, el estado por fotograma y el contador de
permanencia. El tiempo del temporizador es el del vídeo: si el clip dura 5 s,
una vuelta aporta 5 s de evidencia, no 5 s de reloj.

Uso típico, desde la raíz del repo:

    python entrega_v2/scripts/probar_videos.py \
        --pesos models/pesos/yolo26s-pose.pt

Sin rutas usa los clips de `entrega_v2/assets/videos/`. Con `--sin-ventana`
no abre ventana y sirve para comprobar que la cadena no falla.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from visor_comun import (  # el propio directorio está en sys.path
    Procesador,
    SuavizadorDibujo,
    agregar_argumentos_comunes,
    aviso_de_salida,
    dibujar_resultado,
)

import cv2

DIRECTORIO_VIDEOS = Path(__file__).resolve().parents[1] / "assets" / "videos"


def _rutas_por_defecto() -> list[Path]:
    return sorted(DIRECTORIO_VIDEOS.glob("*.mp4"))


def _procesar_video(
    ruta: Path,
    adaptador,
    args: argparse.Namespace,
) -> dict:
    captura = cv2.VideoCapture(str(ruta))
    if not captura.isOpened():
        print(f"error: no se pudo abrir {ruta}", file=sys.stderr)
        return {"frames": 0, "avisos": 0, "estado": "NO_ABIERTO"}

    leida, primer_frame = captura.read()
    if not leida or primer_frame is None:
        captura.release()
        print(f"error: {ruta} no entregó ningún fotograma", file=sys.stderr)
        return {"frames": 0, "avisos": 0, "estado": "SIN_FRAMES"}

    fps = captura.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 25.0

    alto, ancho = primer_frame.shape[:2]
    procesador = Procesador(
        adaptador,
        sesion=f"video-{ruta.stem}",
        conf=args.conf,
        imgsz=args.imgsz,
        dispositivo=args.dispositivo,
        kconf=args.kconf,
        aspecto_min=args.aspecto_min,
        angulo_max=args.angulo_max,
        extension_min=args.extension_min,
        iou_min=args.iou_min,
        persistencia_s=args.persistencia_s,
        rearme_s=args.rearme_s,
        max_gap_s=args.max_gap_s,
        tolerar_huecos=args.tolerar_huecos,
    )

    suavizador = SuavizadorDibujo()
    frames = 0
    avisos = 0
    vueltas = 0
    instante = 0.0
    inicio_reloj = time.perf_counter()
    frame = primer_frame
    ultimo_estado = None

    print(
        f"\n{ruta.name}: {ancho}x{alto}, {fps:.1f} fps, "
        f"umbral provisional {args.persistencia_s:.0f} s"
    )
    try:
        while True:
            event_ns = int(instante * 1e9)
            resultado = procesador.procesar(frame, frame_id=frames, event_ns=event_ns)
            frames += 1

            if resultado.actualizacion.alert is not None:
                avisos += 1
                print(
                    f"  AVISO a los {event_ns / 1e9:.2f} s de vídeo "
                    f"({resultado.observacion.state.value})"
                )
            elif resultado.observacion.state is not ultimo_estado:
                ultimo_estado = resultado.observacion.state
                motivo = (
                    f" ({resultado.observacion.reason})"
                    if resultado.observacion.reason
                    else ""
                )
                print(
                    f"  {event_ns / 1e9:6.2f} s: "
                    f"{resultado.observacion.state.value}{motivo}"
                )

            if not args.sin_ventana:
                transcurrido = max(time.perf_counter() - inicio_reloj, 1e-6)
                mostrado = dibujar_resultado(
                    frame,
                    resultado,
                    fps=frames / transcurrido,
                    fuente=ruta.name,
                    avisos=avisos,
                    persistencia_s=args.persistencia_s,
                    kconf=args.kconf,
                    suavizador=suavizador,
                )
                cv2.imshow("entrega_v2 - prueba con videos", mostrado)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    return {"frames": frames, "avisos": avisos, "estado": "OPERADOR"}

            if args.max_frames and frames >= args.max_frames:
                return {
                    "frames": frames,
                    "avisos": avisos,
                    "estado": resultado.actualizacion.status.value,
                }

            leida, frame = captura.read()
            if not leida or frame is None:
                vueltas += 1
                if args.vueltas and vueltas >= args.vueltas:
                    break
                captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
                leida, frame = captura.read()
                if not leida or frame is None:
                    print(f"  aviso: {ruta.name} no se pudo rebobinar", file=sys.stderr)
                    break
                # Cada vuelta es una sesión nueva: sin esto el temporizador
                # queda bloqueado tras el aviso y no vuelve a alarmar.
                procesador.reiniciar(f"video-{ruta.stem}-vuelta-{vueltas}")
                suavizador.reiniciar()
            instante += 1.0 / fps
    finally:
        captura.release()

    return {
        "frames": frames,
        "avisos": avisos,
        "estado": resultado.actualizacion.status.value,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prueba la pose y el temporizador con vídeos locales en bucle. "
            "No es el runtime evaluado ni una medición de recall."
        )
    )
    parser.add_argument(
        "rutas",
        nargs="*",
        type=Path,
        help="vídeos a reproducir; si se omite, usa assets/videos/*.mp4",
    )
    parser.add_argument(
        "--carpeta",
        type=Path,
        default=None,
        help="directorio del que tomar todos los .mp4",
    )
    parser.add_argument(
        "--vueltas",
        type=int,
        default=0,
        help="vueltas por vídeo; 0 (por defecto) repite hasta que pares",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="detiene cada vídeo tras N fotogramas; 0 no limita",
    )
    agregar_argumentos_comunes(parser)
    args = parser.parse_args(argv)

    if args.pesos is None or not args.pesos.is_file():
        print(f"error: no existe el peso {args.pesos}", file=sys.stderr)
        return 2

    rutas = list(args.rutas)
    if args.carpeta is not None:
        rutas.extend(sorted(args.carpeta.glob("*.mp4")))
    if not rutas:
        rutas = _rutas_por_defecto()
    if not rutas:
        print(
            "error: no hay vídeos; indica rutas o revisa assets/videos",
            file=sys.stderr,
        )
        return 2

    from entrega_v2.pose import PoseAdapter

    try:
        adaptador = PoseAdapter.from_weights(args.pesos)
    except Exception as error:  # el mensaje real importa al operador
        print(f"error al cargar los pesos: {error}", file=sys.stderr)
        return 2

    print(
        "AVISO: umbrales provisionales de prueba; no son la decisión "
        "del runtime ni una medición de recall."
    )
    # Sin ventana no hay forma de parar con 'q': una vuelta por defecto.
    if args.sin_ventana and args.vueltas == 0 and args.max_frames == 0:
        print("  sin ventana: se dará una vuelta por vídeo")
        args.vueltas = 1
    aviso_de_salida(args.sin_ventana)

    resumen = []
    for ruta in rutas:
        if not ruta.is_file():
            print(f"error: no existe {ruta}", file=sys.stderr)
            continue
        resumen.append((ruta, _procesar_video(ruta, adaptador, args)))

    print("\nResumen")
    for ruta, datos in resumen:
        print(
            f"  {ruta.name}: {datos['frames']} frames, "
            f"{datos['avisos']} aviso(s), estado {datos['estado']}"
        )

    if not args.sin_ventana:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
