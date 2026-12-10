"""Visor web local para probar la cadena con vídeos, sin consola.

Arranca un servidor en `127.0.0.1` por defecto (o en `0.0.0.0` con `--host`
para verlo desde otro dispositivo de la red local), procesa el vídeo elegido
con la pose y sirve el fotograma anotado como stream MJPEG. La página permite
pasar al vídeo anterior o siguiente, elegirlo en la lista y pausar.

No es el runtime evaluado: usa umbrales provisionales y un suelo de
fotograma completo. No graba vídeo ni escribe ficheros.

Uso, desde la raíz del repo:

    python entrega_v2/scripts/probar_web.py --pesos models/pesos/yolo26s-pose.pt

Después abre http://127.0.0.1:8765 en el navegador.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from visor_comun import (  # el propio directorio está en sys.path
    RAIZ_ENTREGA,
    LectorSinBuffer,
    Procesador,
    SuavizadorDibujo,
    agregar_argumentos_comunes,
    dibujar_resultado,
)
from diagnostico_sombra import serializar_diagnostico
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine

import cv2

from entrega_v2.contracts import State

PAGINA = RAIZ_ENTREGA / "assets" / "web" / "prueba.html"
DIRECTORIO_VIDEOS = RAIZ_ENTREGA / "assets" / "videos"


def _dispositivo_con_margen(dispositivo: str) -> str:
    """Evita lanzar la inferencia en una GPU que ya está llena.

    Con el cuaderno de entrenamiento ocupando casi toda la tarjeta, pedir
    `cuda` acaba en un fallo de memoria a mitad de prueba. Mejor avisar y
    seguir en CPU: se ve igual, solo va más lento.
    """
    if dispositivo != "cuda":
        return dispositivo
    try:
        import torch  # solo se importa si de verdad se va a usar la GPU

        libre, _ = torch.cuda.mem_get_info()
    except Exception:
        return dispositivo
    if libre < 800 * 2**20:
        print(
            f"AVISO: quedan {libre / 2**20:.0f} MiB libres en la GPU y el "
            "visor necesita ~250; se usa CPU para no provocar un fallo de "
            "memoria al entrenamiento. Fuerza GPU con --dispositivo cuda.",
            flush=True,
        )
        return "cpu"
    return dispositivo


def _ip_de_red() -> str | None:
    """IP de este equipo en la red local, la que puede abrir otro dispositivo.

    Se pregunta al sistema qué interfaz usaría para salir a internet: es más
    fiable que una IP escrita a mano, que cambia cuando el router la renueva.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sonda:
            sonda.connect(("8.8.8.8", 80))
            ip = sonda.getsockname()[0]
    except OSError:
        return None
    return None if ip.startswith("127.") else ip


def _ips_de_este_equipo() -> set[str]:
    """IPs IPv4 locales, para avisar si config_red.txt apunta a otra."""
    ips: set[str] = set()
    try:
        ips.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    try:
        # No envía tráfico: solo pregunta al sistema qué interfaz usaría.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sonda:
            sonda.connect(("8.8.8.8", 80))
            ips.add(sonda.getsockname()[0])
    except OSError:
        pass
    return ips


class Reproductor:
    """Procesa un vídeo cada vez y conserva el último fotograma anotado.

    Todo el acceso al pipeline pasa por un cerrojo: el stream y los botones
    pueden llegar en hilos distintos.
    """

    def __init__(
        self,
        rutas: list[Path],
        adaptador,
        args: argparse.Namespace,
        camara: str | None = None,
    ) -> None:
        if not rutas:
            raise ValueError("no hay vídeos para reproducir")
        self._rutas = rutas
        self._camara = camara
        self._adaptador = adaptador
        self._args = args
        self._lock = threading.Lock()
        self._suavizador = SuavizadorDibujo()
        self._indice = 0
        self._pausado = False
        self._paso_pendiente = False
        self._diagnostico_sombra: dict | None = None
        self._error: str | None = None
        self._captura = None
        self._lector: LectorSinBuffer | None = None
        self._secuencia_vista = 0
        self._procesador: Procesador | None = None
        self._frame = None
        self._ancho = 0
        self._alto = 0
        self._frame_id = 0
        self._instante_s = 0.0
        self._fps_video = 25.0
        self._avisos = 0
        self._estado = "INICIANDO"
        self._motivo: str | None = None
        self._acreditado_s = 0.0
        # Postura del último fotograma: permite avisar "en el suelo" al
        # instante, sin esperar a que venza el umbral de permanencia.
        self._en_suelo = False
        # Diagnóstico solo de cámara: sin esto, un contador que no sube no
        # distingue un hueco de reloj de una asociación rota o de una postura
        # que el modelo no considera suelo.
        self._ultimo_evento_ns: int | None = None
        self._firma_diagnostico: tuple | None = None
        self._ultimo_jpeg: bytes | None = None
        self._inicio_medida = time.perf_counter()
        self._frames_medidos = 0
        self._fps_proceso = 0.0
        # Registro de avisos con el veredicto del operador. Vive en memoria: el
        # visor no escribe ficheros. Cada entrada es un aviso, no un estado.
        self._alertas: list[dict] = []
        self._siguiente_alerta = 0
        self._abrir(0)

    # -- estado -----------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self._rutas)

    @property
    def nombre_fuente(self) -> str:
        """Etiqueta que se pinta sobre el vídeo y en la página."""
        if self._camara:
            return "IP Webcam"
        return self._rutas[self._indice].name

    def nombres(self) -> list[str]:
        return [ruta.name for ruta in self._rutas]

    def estado(self) -> dict:
        with self._lock:
            return {
                "indice": self._indice,
                "total": self.total,
                "nombre": self.nombre_fuente,
                "camara": self._camara is not None,
                "estado": self._estado,
                "motivo": self._motivo,
                "acreditado_s": round(self._acreditado_s, 1),
                "suelo": self._en_suelo,
                "avisos": self._avisos,
                "fps": round(self._fps_proceso, 1),
                "pausado": self._pausado,
                "fotograma": max(0, self._frame_id - 1),
                "instante_s": round(self._instante_s, 3),
                "diagnostico_sombra": self._diagnostico_sombra,
                "umbral_s": self._args.persistencia_s,
                "ancho": self._ancho,
                "alto": self._alto,
                "error": self._error,
                "alertas": [dict(alerta) for alerta in self._alertas[-20:]],
                "veredictos": {
                    "caida": sum(
                        1 for a in self._alertas if a["veredicto"] == "caida"
                    ),
                    "falsa": sum(
                        1 for a in self._alertas if a["veredicto"] == "falsa"
                    ),
                    "pendientes": sum(
                        1 for a in self._alertas if a["veredicto"] is None
                    ),
                },
            }

    # -- ciclo de vida ----------------------------------------------------

    def _cerrar_captura(self) -> None:
        if self._captura is not None:
            self._captura.release()
            self._captura = None
        if self._lector is not None:
            self._lector.close()
            self._lector = None

    def _abrir(self, indice: int) -> None:
        self._cerrar_captura()
        self._indice = indice % len(self._rutas)
        ruta = self._rutas[self._indice]
        self._secuencia_vista = 0

        if self._camara:
            # La cámara se lee en su propio hilo y se descartan los frames
            # viejos: con FFMPEG el búfer no se puede limitar y el retraso
            # crecería con cada minuto de prueba.
            lector = LectorSinBuffer(lambda: cv2.VideoCapture(self._camara))
            frame = lector.esperar_frame(8.0)
            if frame is None:
                lector.close()
                raise RuntimeError(self._mensaje_apertura())
            self._lector = lector
            fps = 25.0
        else:
            captura = cv2.VideoCapture(str(ruta))
            if not captura.isOpened():
                captura.release()
                raise RuntimeError(self._mensaje_apertura())

            leida, frame = captura.read()
            if not leida or frame is None:
                captura.release()
                raise RuntimeError(self._mensaje_apertura())
            self._captura = captura
            fps = captura.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 240:
                fps = 25.0

        alto, ancho = frame.shape[:2]

        self._inicio_video = time.perf_counter()
        self._fps_video = fps
        self._ancho = ancho
        self._alto = alto
        self._frame = frame
        self._diagnostico_sombra = None
        self._frame_id = 0
        self._instante_s = 0.0
        self._vueltas = 0
        self._sesion_base = (
            "web-camara" if self._camara else f"web-{ruta.stem}"
        )
        self._avisos = 0
        self._estado = "INICIANDO"
        self._motivo = None
        self._acreditado_s = 0.0
        self._en_suelo = False
        self._ultimo_evento_ns = None
        self._firma_diagnostico = None
        self._ultimo_jpeg = None
        self._error = None
        self._inicio_medida = time.perf_counter()
        self._frames_medidos = 0
        self._fps_proceso = 0.0
        self._suavizador.reiniciar()
        self._procesador = Procesador(
            self._adaptador,
            sesion=self._sesion_base,
            conf=self._args.conf,
            imgsz=self._args.imgsz,
            dispositivo=self._args.dispositivo,
            kconf=self._args.kconf,
            aspecto_min=self._args.aspecto_min,
            angulo_max=self._args.angulo_max,
            extension_min=self._args.extension_min,
            iou_min=self._args.iou_min,
            persistencia_s=self._args.persistencia_s,
            rearme_s=self._args.rearme_s,
            max_gap_s=self._args.max_gap_s,
            tolerar_huecos=self._args.tolerar_huecos,
        )
        self._motor_sombra = ShadowRuleEngine(confidence_threshold=self._args.kconf)

    def _mensaje_apertura(self) -> str:
        if self._camara:
            return (
                "no se pudo abrir la cámara: revisa que IP Webcam esté "
                "encendido, que el móvil y el PC compartan red y que la IP "
                "del móvil sea la correcta"
            )
        return f"no se pudo abrir {self._rutas[self._indice].name}"

    def cambiar(self, delta: int) -> None:
        with self._lock:
            try:
                self._abrir(self._indice + delta)
            except RuntimeError as error:
                self._error = str(error)

    def seleccionar(self, indice: int) -> None:
        with self._lock:
            try:
                self._abrir(indice)
            except RuntimeError as error:
                self._error = str(error)

    def alternar_pausa(self) -> None:
        with self._lock:
            self._pausado = not self._pausado
            self._paso_pendiente = False

    def avanzar_fotograma(self) -> None:
        with self._lock:
            if self._camara:
                return
            self._pausado = True
            self._paso_pendiente = True

    def intervalo_stream(self) -> float:
        with self._lock:
            if self._pausado:
                return 0.15
            return min(0.5, max(0.005, 1.0 / self._fps_video))

    # -- fotogramas -------------------------------------------------------

    def _registrar_alerta(self, event_ns: int) -> None:
        """Apunta un aviso para que el operador lo pueda juzgar."""
        self._alertas.append(
            {
                "id": self._siguiente_alerta,
                "segundo": round(event_ns / 1e9, 1),
                "estado": self._estado,
                "veredicto": None,
            }
        )
        self._siguiente_alerta += 1
        # Tope de memoria: una prueba larga no debe crecer sin límite.
        if len(self._alertas) > 200:
            del self._alertas[0]

    def marcar_veredicto(self, identificador: int, veredicto: str | None) -> bool:
        """Guarda o borra el veredicto de un aviso concreto."""
        if veredicto not in ("caida", "falsa", None):
            return False
        for alerta in self._alertas:
            if alerta["id"] == identificador:
                alerta["veredicto"] = veredicto
                return True
        return False

    def _diagnostico_camara(self, resultado, event_ns: int, detecciones: int) -> None:
        """Escribe en consola cada cambio de estado/motivo, con el hueco real.

        `dt` es el tiempo entre fotogramas procesados: si supera
        `--max-gap-s`, la acumulación se reinicia por diseño y el contador
        nunca sube. Los motivos `multiples_detecciones` o
        `continuidad_rechazada` indican que la asociación se rompe, otro
        modo de dejar el contador a cero.
        """
        hueco_ms = 0.0
        if self._ultimo_evento_ns is not None:
            hueco_ms = (event_ns - self._ultimo_evento_ns) / 1e6
        self._ultimo_evento_ns = event_ns

        firma = (
            resultado.observacion.state,
            resultado.observacion.reason,
            resultado.actualizacion.reason,
        )
        if firma == self._firma_diagnostico:
            return
        self._firma_diagnostico = firma
        print(
            f"  [{event_ns / 1e9:6.1f} s] {resultado.observacion.state.value:<14}"
            f" motivo={resultado.observacion.reason or '-':<22}"
            f" dt={hueco_ms:5.0f} ms"
            f" acred={resultado.actualizacion.credited_ns / 1e9:4.1f} s"
            f" detecciones={detecciones}",
            flush=True,
        )

    def _leer_siguiente(self) -> None:
        """Avanza un fotograma de vídeo; la cámara la mueve su lector."""
        if self._captura is None or self._camara:
            return
        leida, frame = self._captura.read()
        if not leida or frame is None:
            # Bucle: se vuelve al primer fotograma del mismo vídeo. Es una
            # vuelta nueva, no la continuación de la caída anterior.
            self._captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
            leida, frame = self._captura.read()
            if leida and frame is not None and self._procesador is not None:
                self._vueltas += 1
                self._procesador.reiniciar(
                    f"{self._sesion_base}-vuelta-{self._vueltas}"
                )
                self._motor_sombra.reset()
                self._suavizador.reiniciar()
                self._diagnostico_sombra = None
                self._estado = "IDLE"
                self._motivo = None
                self._acreditado_s = 0.0
        if not leida or frame is None:
            self._frame = None
            self._error = "el vídeo terminó y no se pudo rebobinar"
            return
        self._frame = frame

    def frame_jpeg(self) -> bytes | None:
        """Procesa un fotograma y devuelve el JPEG anotado.

        Con cámara devuelve `None` si todavía no ha llegado un fotograma
        nuevo: repetir el mismo solo gastaría GPU y ancho de banda.
        """
        with self._lock:
            if self._procesador is None:
                return self._ultimo_jpeg
            if self._pausado and not self._paso_pendiente:
                return self._ultimo_jpeg

            if self._camara:
                if self._lector is None:
                    return self._ultimo_jpeg
                frame, secuencia = self._lector.nueva(self._secuencia_vista)
                if frame is None:
                    return None
                self._secuencia_vista = secuencia
                self._frame = frame
            elif self._frame is None:
                return self._ultimo_jpeg

            # En un vídeo el reloj es el del propio vídeo; en una cámara, el
            # tiempo real, porque el temporizador debe medir segundos de verdad.
            if self._camara:
                event_ns = int((time.perf_counter() - self._inicio_video) * 1e9)
            else:
                event_ns = int(self._instante_s * 1e9)
            try:
                resultado = self._procesador.procesar(
                    self._frame, frame_id=self._frame_id, event_ns=event_ns
                )
                shadow_update = self._motor_sombra.update(
                    resultado.detecciones,
                    event_ns=event_ns,
                    session_id=self._procesador.sesion,
                )
            except Exception as error:  # no tumbar el servidor por un frame
                self._error = f"error al procesar: {error}"
                return self._ultimo_jpeg

            self._frame_id += 1
            self._instante_s += 1.0 / self._fps_video
            self._diagnostico_sombra = serializar_diagnostico(
                shadow_update,
                resultado.detecciones,
                confidence_threshold=self._args.kconf,
                event_ns=event_ns,
                session_id=self._procesador.sesion,
                engine=self._motor_sombra,
            )
            self._estado = resultado.actualizacion.status.value
            self._motivo = resultado.observacion.reason
            self._acreditado_s = resultado.actualizacion.credited_ns / 1e9
            self._en_suelo = resultado.observacion.state is State.FLOOR
            if resultado.actualizacion.alert is not None:
                self._avisos += 1
                self._registrar_alerta(event_ns)
                # En vídeo el tiempo es el del clip; en cámara, reloj real.
                # Mezclar las dos etiquetas hacía incomparables los avisos.
                unidad = "de reloj" if self._camara else "de vídeo"
                print(
                    f"  AVISO en {self.nombre_fuente} "
                    f"a los {event_ns / 1e9:.2f} s {unidad}",
                    flush=True,
                )

            if self._camara:
                self._diagnostico_camara(
                    resultado, event_ns, detecciones=len(resultado.detecciones)
                )

            self._frames_medidos += 1
            transcurrido = time.perf_counter() - self._inicio_medida
            if transcurrido >= 1.0:
                self._fps_proceso = self._frames_medidos / transcurrido
                self._inicio_medida = time.perf_counter()
                self._frames_medidos = 0

            anotado = dibujar_resultado(
                self._frame,
                resultado,
                fps=self._fps_proceso,
                fuente=self.nombre_fuente,
                avisos=self._avisos,
                persistencia_s=self._args.persistencia_s,
                kconf=self._args.kconf,
                suavizador=self._suavizador,
            )
            _dibujar_confianzas(
                anotado, resultado.detecciones, self._args.kconf
            )
            ok, bufer = cv2.imencode(
                ".jpg",
                anotado,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._args.jpg_calidad],
            )
            if ok:
                self._ultimo_jpeg = bufer.tobytes()

            self._leer_siguiente()
            self._paso_pendiente = False
            return self._ultimo_jpeg


def _crear_handler(reproductor: Reproductor):
    pagina_html = PAGINA.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, formato, *args):  # silencio: es una app local
            return

        def _json(self, datos: dict) -> None:
            cuerpo = json.dumps(datos, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def _texto(self, codigo: int, texto: str) -> None:
            cuerpo = texto.encode("utf-8")
            self.send_response(codigo)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self) -> None:  # noqa: N802 (API de http.server)
            ruta = urlparse(self.path).path
            if ruta == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(pagina_html)))
                self.end_headers()
                self.wfile.write(pagina_html)
            elif ruta == "/lista":
                self._json({"nombres": reproductor.nombres()})
            elif ruta == "/estado":
                self._json(reproductor.estado())
            elif ruta == "/video_feed":
                self._stream()
            else:
                self._texto(404, "no encontrado")

        def _stream(self) -> None:
            self.send_response(200)
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=frame"
            )
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    jpeg = reproductor.frame_jpeg()
                    if jpeg is None:
                        # Aún no hay fotograma nuevo de la cámara.
                        time.sleep(0.01)
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(jpeg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                    time.sleep(reproductor.intervalo_stream())
            except OSError:
                # Incluye BrokenPipe, ConnectionReset y ConnectionAborted:
                # el navegador cerró la pestaña o cambió de página.
                return

        def do_POST(self) -> None:  # noqa: N802
            partes = urlparse(self.path)
            if partes.path == "/siguiente":
                reproductor.cambiar(1)
            elif partes.path == "/anterior":
                reproductor.cambiar(-1)
            elif partes.path == "/pausa":
                reproductor.alternar_pausa()
            elif partes.path == "/paso":
                reproductor.avanzar_fotograma()
            elif partes.path == "/veredicto":
                valores = parse_qs(partes.query)
                identificadores = valores.get("id")
                marcas = valores.get("valor")
                if not identificadores or not marcas:
                    self._texto(400, "faltan id o valor")
                    return
                try:
                    identificador = int(identificadores[0])
                except ValueError:
                    self._texto(400, "id no válido")
                    return
                if not reproductor.marcar_veredicto(identificador, marcas[0]):
                    self._texto(400, "veredicto no válido")
                    return
            elif partes.path == "/seleccionar":
                valores = parse_qs(partes.query).get("i")
                if not valores:
                    self._texto(400, "falta el índice")
                    return
                try:
                    reproductor.seleccionar(int(valores[0]))
                except ValueError:
                    self._texto(400, "índice no válido")
                    return
            else:
                self._texto(404, "no encontrado")
                return
            self._json(reproductor.estado())

    return Handler


def _dibujar_confianzas(imagen, detecciones, umbral: float) -> None:
    """Etiqueta la confianza en el visor web, sin cambiar otros visores."""
    for detection in detecciones:
        for point in detection.keypoints:
            color = (0, 200, 0) if point.confidence >= umbral else (0, 0, 255)
            cv2.putText(
                imagen,
                f"{point.confidence:.2f}",
                (int(point.x) + 5, int(point.y) - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Visor web con pose, estado y avisos. Escucha en 127.0.0.1 por "
            "defecto; con --host 0.0.0.0 se publica en la red local. No es "
            "el runtime evaluado."
        )
    )
    parser.add_argument("rutas", nargs="*", type=Path)
    parser.add_argument("--carpeta", type=Path, default=None)
    parser.add_argument(
        "--camara",
        default=None,
        metavar="URL",
        help=(
            "prueba con una cámara en directo en vez de con los vídeos; "
            "por ejemplo http://192.168.1.50:8080/video (IP Webcam)"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--puerto", type=int, default=8765)
    parser.add_argument(
        "--abrir",
        action="store_true",
        help="abre la página en el navegador al arrancar",
    )
    parser.add_argument(
        "--abrir-url",
        default=None,
        help=(
            "URL que se abre con --abrir; útil al publicar en la red local "
            "(por ejemplo http://192.168.1.132:8765/)"
        ),
    )
    parser.add_argument(
        "--abrir-en-red",
        action="store_true",
        help=(
            "abre la IP de este equipo en la red local (se detecta sola) "
            "en vez de 127.0.0.1"
        ),
    )
    parser.add_argument(
        "--jpg-calidad",
        type=int,
        default=90,
        help="calidad JPEG del stream (1-100); el vídeo se re-codifica para dibujar la pose",
    )
    agregar_argumentos_comunes(parser, incluir_sin_ventana=False)
    args = parser.parse_args(argv)

    if args.pesos is None or not args.pesos.is_file():
        print(f"error: no existe el peso {args.pesos}", file=sys.stderr)
        return 2

    if args.camara:
        # Con cámara no hay lista ni navegación: una única fuente en directo.
        # El nombre es solo para la página; la captura usa la URL.
        rutas = [Path("camara-ip")]
    else:
        rutas = list(args.rutas)
        if args.carpeta is not None:
            rutas.extend(sorted(args.carpeta.glob("*.mp4")))
        if not rutas:
            rutas = sorted(DIRECTORIO_VIDEOS.glob("*.mp4"))
        rutas = [ruta for ruta in rutas if ruta.is_file()]
        if not rutas:
            print("error: no hay vídeos que reproducir", file=sys.stderr)
            return 2

    args.dispositivo = _dispositivo_con_margen(args.dispositivo)

    from entrega_v2.pose import PoseAdapter

    try:
        adaptador = PoseAdapter.from_weights(args.pesos)
    except Exception as error:
        print(f"error al cargar los pesos: {error}", file=sys.stderr)
        return 2
    # Deja claro en la consola que el modelo esta cargado y donde corre: sin
    # esta linea, una pagina en blanco no distingue "no ha cargado" de "aun no
    # ha llegado el primer fotograma".
    print(f"  pesos: {args.pesos}  (dispositivo: {args.dispositivo})", flush=True)
    if args.camara:
        # Solo el host: la URL podría llevar usuario y contraseña.
        print(f"  fuente: cámara {urlparse(args.camara).netloc}", flush=True)

    try:
        reproductor = Reproductor(rutas, adaptador, args, camara=args.camara)
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    servidor = ThreadingHTTPServer(
        (args.host, args.puerto), _crear_handler(reproductor)
    )
    if args.host in ("0.0.0.0", "::"):
        url_local = f"http://127.0.0.1:{args.puerto}/"
    else:
        url_local = f"http://{args.host}:{args.puerto}/"
    url_abrir = args.abrir_url or url_local
    if args.abrir_en_red:
        ip_red = _ip_de_red()
        if ip_red is None:
            print(
                "AVISO: no he podido detectar la IP de red; se abre "
                "127.0.0.1. Usa --abrir-url para indicar otra.",
                flush=True,
            )
        else:
            url_abrir = f"http://{ip_red}:{args.puerto}/"
            print(f"  IP de este equipo en la red: {ip_red}", flush=True)

    print(
        "AVISO: umbrales provisionales de prueba; no son la decisión "
        "del runtime ni una medición de recall."
    )
    if args.host in ("0.0.0.0", "::"):
        print(
            "AVISO: visor publicado en la red local sin autenticación; "
            "úsalo solo en una red de confianza."
        )
        print(f"  acceso local: {url_local}")
        print(f"  acceso desde otro dispositivo: {url_abrir}")
        if args.abrir_url:
            host_configurado = urlparse(args.abrir_url).hostname
            locales = _ips_de_este_equipo()
            if (
                host_configurado
                and host_configurado not in locales
                and host_configurado not in ("127.0.0.1", "localhost")
            ):
                print(
                    f"AVISO: {host_configurado} no es una IP de este equipo. "
                    f"IPs detectadas: {', '.join(sorted(locales)) or 'ninguna'}. "
                    "Revisa entrega_v2/lanzadores/config_red.txt."
                )
    print(f"Visor web en {url_abrir}  (Ctrl+C para parar)")
    if args.abrir:
        webbrowser.open(url_abrir)

    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        print("\nservidor detenido")
    finally:
        servidor.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
