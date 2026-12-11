"""Prueba en directo con una cámara local o la IP Webcam.

Abre la fuente, ejecuta la pose, aplica el temporizador y muestra la ventana
con cajas, keypoints, estado y avisos. No graba imágenes ni escribe ficheros.

Uso típico desde la raíz del repo:

    python entrega_v2/scripts/probar_camara.py \
        --pesos models/pesos/yolo26s-pose.pt \
        --url http://192.168.1.139:8080/video

Con una cámara del equipo, usa `--indice 0`. Los umbrales son provisionales:
sirven para ver funcionar la cadena en cualquier sala, no para
declarar resultados.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from visor_comun import (
    LectorSinBuffer,
    Procesador,
    SuavizadorDibujo,
    agregar_argumentos_comunes,
    aviso_de_salida,
    dibujar_resultado,
)

import cv2
from motor_prueba import crear_motor_prueba


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prueba en directo con cámara: pose, postura y temporizador. "
            "No es el runtime evaluado ni una medición de recall."
        )
    )
    parser.add_argument(
        "--url",
        default=None,
        help="URL de la cámara IP, por ejemplo http://192.168.1.139:8080/video",
    )
    parser.add_argument(
        "--indice",
        type=int,
        default=0,
        help="índice de cámara local cuando no se usa --url",
    )
    parser.add_argument(
        "--fps-objetivo",
        type=float,
        default=8.0,
        help="cadencia máxima de decisión; 0 no limita",
    )
    parser.add_argument(
        "--duracion-s",
        type=float,
        default=0.0,
        help="detiene la prueba tras N segundos; 0 no limita",
    )
    agregar_argumentos_comunes(parser)
    args = parser.parse_args(argv)

    if args.pesos is None or not args.pesos.is_file():
        print(f"error: no existe el peso {args.pesos}", file=sys.stderr)
        return 2

    fuente = args.url if args.url is not None else args.indice
    # El hilo lector descarta los fotogramas viejos: con una cámara MJPEG el
    # búfer de FFMPEG no se puede limitar y, sin esto, el retraso crece.
    lector = LectorSinBuffer(lambda: cv2.VideoCapture(fuente))
    primer_frame = lector.esperar_frame(8.0)
    if primer_frame is None:
        lector.close()
        # No se repite la URL: puede contener credenciales.
        print("error: no se pudo abrir la cámara", file=sys.stderr)
        return 2

    alto, ancho = primer_frame.shape[:2]
    print(f"Cámara: {ancho}x{alto}; umbral provisional {args.persistencia_s:.0f} s")

    from entrega_v2.pose import PoseAdapter

    try:
        adaptador = PoseAdapter.from_weights(args.pesos)
    except Exception as error:  # el mensaje real importa al operador
        lector.close()
        print(f"error al cargar los pesos: {error}", file=sys.stderr)
        return 2

    procesador = Procesador(
        adaptador,
        sesion="camara-prueba",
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
    motor_sombra = crear_motor_prueba()

    print(
        "AVISO: umbrales provisionales de prueba; no son la decisión "
        "del runtime ni una medición de recall."
    )
    aviso_de_salida(args.sin_ventana)

    suavizador = SuavizadorDibujo()
    frames = 0
    avisos = 0
    fallos_seguidos = 0
    ultimo_estado = None
    estados_tracks: dict[int, tuple[str, str, str | None]] = {}
    inicio = time.perf_counter()
    periodo_s = 1.0 / args.fps_objetivo if args.fps_objetivo > 0 else 0.0
    siguiente_turno = inicio
    ultima_secuencia = lector.secuencia

    try:
        while True:
            frame, secuencia = lector.nueva(ultima_secuencia)
            if frame is None:
                fallos_seguidos += 1
                if fallos_seguidos >= 30:
                    print(
                        "error: la cámara dejó de entregar fotogramas",
                        file=sys.stderr,
                    )
                    break
                time.sleep(0.05)
                continue
            ultima_secuencia = secuencia
            fallos_seguidos = 0

            event_ns = time.monotonic_ns()
            try:
                resultado = procesador.procesar(
                    frame, frame_id=frames, event_ns=event_ns
                )
                shadow_update = motor_sombra.update(
                    resultado.detecciones,
                    event_ns=event_ns,
                    session_id="camara-prueba",
                )
            except Exception as error:
                print(f"error al procesar el fotograma: {error}", file=sys.stderr)
                break
            frames += 1
            fallos_seguidos = 0
            for track in shadow_update.tracks:
                estado_track = (
                    track.raw_posture.posture.value
                    if track.raw_posture is not None
                    else "UNKNOWN",
                    track.fall.status.value,
                    track.fall.reason or track.stabilized_posture.reason,
                )
                if estados_tracks.get(track.track_id) != estado_track:
                    posture, fall_status, reason = estado_track
                    reason_text = f" ({reason})" if reason else ""
                    print(
                        f"  ID {track.track_id}: {posture} · "
                        f"{fall_status}{reason_text}"
                    )
                    estados_tracks[track.track_id] = estado_track
                if track.fall.event is not None:
                    print(
                        f"  AVISO DE CAÍDA ID {track.track_id} "
                        f"({track.fall.reason or 'evento confirmado'})"
                    )

            if resultado.actualizacion.alert is not None:
                avisos += 1
                print(
                    f"  AVISO a los {event_ns / 1e9:.2f} s de reloj "
                    f"({resultado.observacion.state.value})"
                )
            elif resultado.observacion.state is not ultimo_estado:
                ultimo_estado = resultado.observacion.state
                motivo = (
                    f" ({resultado.observacion.reason})"
                    if resultado.observacion.reason
                    else ""
                )
                print(f"  {resultado.observacion.state.value}{motivo}")

            if not args.sin_ventana:
                transcurrido = max(time.perf_counter() - inicio, 1e-6)
                mostrado = dibujar_resultado(
                    frame,
                    resultado,
                    fps=frames / transcurrido,
                    fuente="camara",
                    avisos=avisos,
                    persistencia_s=args.persistencia_s,
                    kconf=args.kconf,
                    suavizador=suavizador,
                    shadow_update=shadow_update,
                )
                cv2.imshow("entrega_v2 - prueba con camara", mostrado)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break

            if args.duracion_s and time.perf_counter() - inicio >= args.duracion_s:
                break

            if periodo_s:
                siguiente_turno += periodo_s
                espera = siguiente_turno - time.perf_counter()
                if espera > 0:
                    time.sleep(espera)
                else:
                    # Un retraso no se recupera con una ráfaga.
                    siguiente_turno = time.perf_counter()
    except KeyboardInterrupt:
        print("\ncámara: detenida por el operador")
    finally:
        lector.close()
        if not args.sin_ventana:
            cv2.destroyAllWindows()

    print(
        f"Prueba terminada: {frames} frames, {avisos} aviso(s), "
        f"{frames / max(time.perf_counter() - inicio, 1e-6):.1f} fps procesados"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
