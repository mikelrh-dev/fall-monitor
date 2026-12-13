"""Prueba en directo con una cámara local o la IP Webcam.

Abre la fuente, ejecuta la pose, aplica el temporizador y muestra la ventana
con cajas, keypoints, estado y avisos. No graba imágenes ni escribe ficheros.

Uso típico desde la raíz del repo:

    python fallmonitor/scripts/probar_camara.py \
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
    RegistroMetricas,
    ResultadoFrame,
    SuavizadorDibujo,
    agregar_argumentos_comunes,
    aviso_de_salida,
    crear_permanencia_multi,
    dibujar_resultado,
)

import cv2
from motor_prueba import crear_motor_prueba


def _instante_evento(lector) -> int:
    """Instante del fotograma: el de captura si el lector lo expone.

    Sin sello (lector sin `instante_ns` o aún sin entregar ninguno) se usa
    el reloj de proceso en el momento de procesar, como hasta ahora.
    """
    instante = getattr(lector, "instante_ns", None)
    return int(instante) if instante is not None else time.monotonic_ns()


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
        default=15.0,
        help=(
            "cadencia máxima de decisión; 0 no limita. Si el procesado va "
            "más lento, manda el último fotograma (sin ráfaga de recuperación) "
            "y los intermedios se descartan: el objetivo no garantiza la "
            "cadencia real, que se muestra en pantalla y en el resumen"
        ),
    )
    parser.add_argument(
        "--perfil",
        default=None,
        help=(
            "perfil del motor sombra (allowlist de motor_prueba; por "
            "defecto, el vigente motor_simple_v1). La cadencia habitual "
            "de los lanzadores es 15 FPS con --conf 0.10."
        ),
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
    lector = LectorSinBuffer(
        lambda: cv2.VideoCapture(fuente),
        ancho_solicitado=1280,
        alto_solicitado=720,
        fps_solicitado=30.0,
    )
    primer_frame = lector.esperar_frame(8.0)
    if primer_frame is None:
        lector.close()
        # No se repite la URL: puede contener credenciales.
        print("error: no se pudo abrir la cámara", file=sys.stderr)
        return 2

    alto, ancho = primer_frame.shape[:2]
    print(f"Cámara: {ancho}x{alto}; umbral provisional {args.persistencia_s:.0f} s")
    negociado = getattr(lector, "negociado", None)
    if negociado is not None:
        print(f"Cámara negociada: {negociado[1]}x{negociado[2]} a "
              f"{negociado[0]:.1f} fps (objetivo de decisión: "
              f"{args.fps_objetivo:g} fps)")

    from fallmonitor.pose import PoseAdapter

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
    motor_sombra = (crear_motor_prueba() if getattr(args, "perfil", None) is None
                    else crear_motor_prueba(perfil=args.perfil))
    permanencia_multi = crear_permanencia_multi(args, bilateral_sombra=True)

    print(
        "AVISO: umbrales provisionales de prueba; no son la decisión "
        "del runtime ni una medición de recall."
    )
    aviso_de_salida(args.sin_ventana)

    suavizador = SuavizadorDibujo()
    registro_metricas = RegistroMetricas(getattr(args, "log_metricas", None))
    ultimo_evento_log_ns = None
    frames = 0
    avisos_caida = 0
    avisos_permanencia = 0
    fallos_seguidos = 0
    ultimo_estado = None
    estados_tracks: dict[int, tuple[str, str, str | None, str | None, float | None]] = {}
    inicio = time.perf_counter()
    # Origen para los segundos mostrados: monotonic_ns es absoluto, así que
    # los textos usan el tiempo relativo a este origen (los deltas internos
    # del motor no cambian).
    origen_ns = time.monotonic_ns()
    # Rejilla de seleccion por timestamp de captura (misma semantica que la
    # web): se procesa ~1 frame por intervalo objetivo, sin rafagas tras un
    # retraso. El motor ve la misma cadencia que en los videos.
    from fractions import Fraction

    intervalo_ns = (
        Fraction(1_000_000_000, 1) / Fraction(str(args.fps_objetivo))
        if args.fps_objetivo > 0 else None
    )
    siguiente_rel_ns = Fraction(0)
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

            event_ns = _instante_evento(lector)
            if intervalo_ns is not None:
                rel_ns = max(0, event_ns - origen_ns)
                if Fraction(rel_ns) + Fraction(1, 2) < siguiente_rel_ns:
                    continue  # fuera de la rejilla: se descarta al leer
                while siguiente_rel_ns <= rel_ns:
                    siguiente_rel_ns += intervalo_ns
            permanencia_todos = {}
            _t0_proceso = time.perf_counter()
            try:
                resultado = procesador.procesar(
                    frame, frame_id=frames, event_ns=event_ns
                )
                shadow_update = motor_sombra.update(
                    resultado.detecciones,
                    event_ns=event_ns,
                    session_id="camara-prueba",
                )
                if shadow_update.tracks:
                    permanencia_todos = permanencia_multi.actualizar(
                        shadow_update.tracks,
                        event_ns=event_ns,
                        session_id="camara-prueba",
                    )
            except Exception as error:
                print(f"error al procesar el fotograma: {error}", file=sys.stderr)
                break
            frames += 1
            _t1_proceso = time.perf_counter()
            fallos_seguidos = 0
            # El sello de captura puede ser anterior al origen si el primer
            # fotograma ya estaba leído al fijarlo: el texto nunca va negativo.
            segundos_reloj = max(0.0, (event_ns - origen_ns) / 1e9)
            ids_presentes = {track.track_id for track in shadow_update.tracks}
            permanencia = {
                track_id: resultado_perm
                for track_id, resultado_perm in permanencia_todos.items()
                if track_id in ids_presentes
            }
            for track in shadow_update.tracks:
                resultado_perm = permanencia.get(track.track_id)
                estado_track = (
                    track.raw_posture.posture.value
                    if track.raw_posture is not None
                    else "UNKNOWN",
                    track.fall.status.value,
                    track.fall.reason or track.stabilized_posture.reason,
                    resultado_perm.actualizacion.status.value
                    if resultado_perm is not None
                    else None,
                    round(resultado_perm.actualizacion.credited_ns / 1e9, 1)
                    if resultado_perm is not None
                    else None,
                )
                if estados_tracks.get(track.track_id) != estado_track:
                    posture, fall_status, reason, perm_estado, perm_acreditado = estado_track
                    reason_text = f" ({reason})" if reason else ""
                    perm_text = (
                        f" · permanencia {perm_estado} {perm_acreditado:.1f} s"
                        if perm_estado is not None
                        else ""
                    )
                    print(
                        f"  ID {track.track_id}: {posture} · "
                        f"{fall_status}{reason_text}{perm_text}"
                    )
                    estados_tracks[track.track_id] = estado_track
                if track.fall.event is not None:
                    avisos_caida += 1
                    print(
                        f"  AVISO DE CAÍDA ID {track.track_id} "
                        f"({track.fall.reason or 'evento confirmado'})"
                    )
                if (
                    resultado_perm is not None
                    and resultado_perm.actualizacion.alert is not None
                ):
                    avisos_permanencia += 1
                    print(
                        f"  AVISO PERMANENCIA ID {track.track_id} "
                        f"a los {segundos_reloj:.2f} s de reloj"
                    )

            if permanencia:
                pass  # Los avisos por track ya se han contado arriba.
            elif resultado.actualizacion.alert is not None:
                avisos_permanencia += 1
                print(
                    f"  AVISO PERMANENCIA a los {segundos_reloj:.2f} s de reloj "
                    f"({resultado.observacion.state.value})"
                )
            elif resultado.observacion.state is not ultimo_estado:
                ultimo_estado = resultado.observacion.state
                motivo = (
                    f" ({resultado.observacion.reason})"
                    if resultado.observacion.reason
                    else ""
                )
                print(f"  {resultado.observacion.state.value} (legacy){motivo}")

            if registro_metricas.activo:
                _instante_cap = getattr(lector, "instante_ns", None)
                registro_metricas.registrar({
                    "modo": "camara-directa",
                    "event_ns": int(event_ns),
                    "delta_prev_ns": (
                        event_ns - ultimo_evento_log_ns
                        if ultimo_evento_log_ns is not None else None),
                    "instante_captura_ns": _instante_cap,
                    "edad_frame_ms": (
                        round((time.monotonic_ns() - _instante_cap) / 1e6, 3)
                        if _instante_cap else None),
                    "secuencia": int(secuencia),
                    "descartados": getattr(lector, "descartados", None),
                    "detecciones_n": len(resultado.detecciones),
                    "track_ids": [t.track_id for t in shadow_update.tracks],
                    "estado": resultado.actualizacion.status.value,
                    "motivo": resultado.observacion.reason,
                    "acreditado_s": resultado.actualizacion.credited_ns / 1e9,
                    "avisos_caida": avisos_caida,
                    "avisos_permanencia": avisos_permanencia,
                    "ms_proceso": round((_t1_proceso - _t0_proceso) * 1000, 3),
                })
                ultimo_evento_log_ns = event_ns

            if getattr(motor_sombra, "filtro_activo", False):
                # Dibujo coherente con la web: solo detecciones visibles
                # (las sospechosas iniciales retenidas aun se procesan).
                resultado = ResultadoFrame(
                    motor_sombra.detecciones_visibles,
                    resultado.observacion, resultado.actualizacion)

            if not args.sin_ventana:
                transcurrido = max(time.perf_counter() - inicio, 1e-6)
                mostrado = dibujar_resultado(
                    frame,
                    resultado,
                    fps=frames / transcurrido,
                    fuente="camara",
                    avisos=avisos_caida + avisos_permanencia,
                    persistencia_s=args.persistencia_s,
                    kconf=args.kconf,
                    suavizador=suavizador,
                    shadow_update=shadow_update,
                    permanencia_por_track=permanencia or None,
                )
                _fps_proc = frames / max(time.perf_counter() - inicio, 1e-6)
                _alto_img = mostrado.shape[0]
                _textos = [
                    f"perfil {getattr(args, 'perfil', None) or 'motor_simple_v1'} | "
                    f"objetivo {args.fps_objetivo:g} fps | "
                    f"proceso {_fps_proc:.1f} fps | "
                    f"descartados {getattr(lector, 'descartados', 0)}",
                ]
                if args.fps_objetivo > 0 and _fps_proc < 0.8 * args.fps_objetivo:
                    _textos.append("AVISO: no sostiene la cadencia objetivo "
                                   "(se procesa el ultimo fotograma)")
                for _i, _texto in enumerate(_textos):
                    cv2.putText(mostrado, _texto, (8, _alto_img - 30 + _i * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (255, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow("fallmonitor - prueba con camara", mostrado)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break

            if time.perf_counter() - inicio - getattr(args, "_ultimo_resumen", 0) >= 5.0:
                args._ultimo_resumen = time.perf_counter() - inicio
                _fps_now = frames / max(time.perf_counter() - inicio, 1e-6)
                print(f"cadencia: proceso {_fps_now:.1f} fps (objetivo "
                      f"{args.fps_objetivo:g}), descartados "
                      f"{getattr(lector, 'descartados', 0)}, "
                      f"avisos_caida={avisos_caida} avisos_permanencia={avisos_permanencia}",
                      flush=True)

            if args.duracion_s and time.perf_counter() - inicio >= args.duracion_s:
                break

            # Sin sleep por reloj de pared: la rejilla por timestamp ya
            # descarta los frames intermedios al leer (como en la web).
    except KeyboardInterrupt:
        print("\ncámara: detenida por el operador")
    finally:
        registro_metricas.cerrar()
        lector.close()
        if not args.sin_ventana:
            cv2.destroyAllWindows()

    print(
        f"Prueba terminada: {frames} frames, {avisos_caida} aviso(s) de caída, "
        f"{avisos_permanencia} de permanencia, "
        f"{frames / max(time.perf_counter() - inicio, 1e-6):.1f} fps procesados, "
        f"{getattr(lector, 'descartados', 0)} fotograma(s) descartados en cámara"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
