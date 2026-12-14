"""Utilidades compartidas por los visores de prueba.

Estos visores **no son el runtime evaluado**: usan umbrales provisionales para
poder ver la pose, la postura y el temporizador sin calibrar nada. El perfil de
referencia es la plantilla de perfil s1280 (archivada; ver tests/test_config.py).

El suelo es siempre el fotograma completo: cualquier persona tumbada cuenta, no
hay polígonos ni exclusiones de muebles.
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
if str(RAIZ_ENTREGA / "src") not in sys.path:
    sys.path.insert(0, str(RAIZ_ENTREGA / "src"))

import cv2  # noqa: E402  (se importa tras ajustar sys.path)

from fallmonitor.contracts import (  # noqa: E402
    Detection,
    FramePacket,
    Observation,
    State,
)
from fallmonitor.pose import PoseAdapter  # noqa: E402
from fallmonitor.reglas.clasificador_postura import Posture  # noqa: E402
from fallmonitor.reglas import (  # noqa: E402
    FloorTimer,
    GeometryCriteria,
    GeometryEvaluator,
    TimerUpdate,
)
from fallmonitor.reglas.permanencia_multi import PermanenciaMultiTrack  # noqa: E402
from fallmonitor.reglas.rasgos_pose import extract_pose_features  # noqa: E402


# Lector de caché de predicciones (antes en evaluar_reglas_cacheadas, archivado).
def _read_event_cache(path: Path, *, cache_id: str, split: str) -> tuple[dict, list[dict]]:
    """Valida cabecera/cierre de una caché de evento y devuelve sus frames."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"caché de evento incompleta: {path}")
    decoded = [json.loads(line) for line in lines]
    header = decoded[0]
    footer = decoded[-1]
    if (
        header.get("type") != "header"
        or header.get("cache_id") != cache_id
        or header.get("split") != split
        or footer.get("type") != "complete"
    ):
        raise ValueError(f"cabecera o cierre inválido: {path}")
    frames = [record for record in decoded[1:-1] if record.get("type") == "frame"]
    if footer.get("frame_count") != len(frames):
        raise ValueError(f"conteo de frames no coincide: {path}")
    if any(record.get("split") != split for record in frames):
        raise ValueError(f"split de frame no coincide: {path}")
    return header, frames


# Colores BGR de OpenCV.
VERDE = (0, 200, 0)
ROJO = (0, 0, 255)
AMARILLO = (0, 220, 255)
NARANJA = (0, 140, 255)
GRIS = (160, 160, 160)
BLANCO = (255, 255, 255)

# Conexiones del esqueleto COCO-17 que devuelve yolo*-pose.
# Se dibujan solo si los dos extremos superan el umbral de keypoints.
ESQUELETO_COCO = (
    (5, 6),    # hombros
    (5, 7), (7, 9),      # brazo izquierdo
    (6, 8), (8, 10),     # brazo derecho
    (5, 11), (11, 13), (13, 15),  # pierna izquierda
    (6, 12), (12, 14), (14, 16),  # pierna derecha
    (11, 12),  # caderas
    (0, 1), (0, 2), (1, 3), (2, 4),  # cabeza
)

# Un solo nivel de alerta por track decide el color de la caja, del
# esqueleto y de la etiqueta. Es representación: no altera ninguna
# decisión del motor. Estar tumbado sin candidata ni confirmación es
# "normal" (verde); la permanencia avisada se pinta naranja.
COLOR_POR_NIVEL = {
    "caida": ROJO,
    "evaluando": AMARILLO,
    "permanencia": NARANJA,
    "sin-evidencia": GRIS,
    "normal": VERDE,
}

TEXTO_CAIDA_POR_NIVEL = {
    "caida": "CAIDA CONFIRMADA",
    "evaluando": "EVALUANDO MOVIMIENTO",
    "permanencia": "PERMANENCIA",
}

TEXTO_PANEL_POR_NIVEL = {
    "caida": "CAIDA DETECTADA",
    "evaluando": "EVALUANDO MOVIMIENTO",
    "permanencia": "PERMANENCIA EN SUELO",
    "sin-evidencia": "SIN EVIDENCIA SUFICIENTE",
    "normal": "SIN CAIDA",
}


def agregar_argumentos_comunes(
    parser: argparse.ArgumentParser, *, incluir_sin_ventana: bool = True
) -> None:
    """Opciones de modelo y de decisión provisional para los visores."""
    parser.add_argument(
        "--pesos",
        type=Path,
        required=True,
        help="peso local de pose, por ejemplo models/pesos/yolo26s-pose.pt",
    )
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--dispositivo",
        default="cuda",
        help="'cuda', 'cuda:0' o 'cpu'",
    )
    parser.add_argument(
        "--kconf",
        type=float,
        default=0.5,
        help="confianza mínima de keypoints para tronco y pierna",
    )
    parser.add_argument(
        "--aspecto-min",
        type=float,
        default=1.1,
        help="ancho/alto mínimo de la caja tumbada (provisional)",
    )
    parser.add_argument(
        "--angulo-max",
        type=float,
        default=60.0,
        help="ángulo máximo del tronco respecto a la vertical (provisional)",
    )
    parser.add_argument(
        "--extension-min",
        type=float,
        default=160.0,
        help="extensión mínima cadera-rodilla-tobillo (provisional)",
    )
    parser.add_argument(
        "--iou-min",
        type=float,
        default=0.3,
        help="IoU mínimo para mantener la misma persona entre frames",
    )
    parser.add_argument(
        "--persistencia-s",
        type=float,
        default=3.0,
        help=(
            "segundos en el suelo para avisar; 3 s es una demo para clips cortos, "
            "no el contrato de 120 s"
        ),
    )
    parser.add_argument("--rearme-s", type=float, default=2.0)
    parser.add_argument(
        "--max-gap-s",
        type=float,
        default=0.5,
        help="hueco máximo entre observaciones de suelo",
    )
    parser.add_argument(
        "--tolerar-huecos",
        action="store_true",
        help=(
            "no reinicia la acumulación por posturas no concluyentes o "
            "huecos breves (hasta --max-gap-s) y abona ese hueco; pensado "
            "para la demo con cámara y confirmación del operador"
        ),
    )
    parser.add_argument(
        "--log-metricas",
        type=Path,
        default=None,
        help="ruta JSONL de telemetría por fotograma procesado (vacío: sin registro)",
    )
    parser.add_argument(
        "--max-edad-cola-ms",
        type=int,
        default=200,
        help="edad máxima al extraer de la cola en cámara (0: sin cota)",
    )
    if incluir_sin_ventana:
        parser.add_argument(
            "--sin-ventana",
            action="store_true",
            help="no abre ventana; útil para probar sin pantalla",
        )


class RegistroMetricas:
    """Escritor JSONL bufferizado de telemetría por fotograma.

    Sin ruta es inerte. Las filas se acumulan y se vuelcan en bloques
    para no introducir un flush por frame en el bucle de procesado.
    """

    def __init__(self, ruta=None) -> None:
        self._ruta = Path(ruta) if ruta else None
        self._filas: list[str] = []
        self._lock = threading.Lock()
        self._fh = None
        if self._ruta is not None:
            self._ruta.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self._ruta.open("a", encoding="utf-8", buffering=8192)

    @property
    def activo(self) -> bool:
        return self._fh is not None

    def registrar(self, fila: dict) -> None:
        if self._fh is None:
            return
        linea = json.dumps(fila, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._filas.append(linea)
            if len(self._filas) >= 200:
                self._volcar_locked()

    def _volcar_locked(self) -> None:
        if self._filas and self._fh is not None:
            self._fh.write("\n".join(self._filas) + "\n")
            self._filas.clear()

    def cerrar(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._volcar_locked()
                self._fh.close()
                self._fh = None


class LectorSinBuffer:
    """Lee una cámara en un hilo y conserva solo el fotograma más reciente.

    `CAP_PROP_BUFFERSIZE` no basta: el backend FFMPEG, que es el que usa
    OpenCV para una URL MJPEG, lo rechaza y sigue acumulando fotogramas. Si
    se lee uno por cada uno que se procesa, el búfer crece y la imagen se
    retrasa cada vez más (no solo baja el fps: aumenta la latencia).

    Aquí el hilo lee sin parar y sustituye el frame pendiente, de modo que
    quien procesa siempre recibe el más nuevo y los viejos se descartan.
    Es seguro para el temporizador: la decisión usa el reloj real del
    fotograma, no cuántos frames se hayan podido saltar.
    """

    def __init__(
        self,
        abrir_captura,
        *,
        reintentos_para_reabrir: int = 30,
        ancho_solicitado: int | None = None,
        alto_solicitado: int | None = None,
        fps_solicitado: float | None = None,
    ) -> None:
        if ancho_solicitado is not None and ancho_solicitado <= 0:
            raise ValueError("ancho_solicitado debe ser positivo")
        if alto_solicitado is not None and alto_solicitado <= 0:
            raise ValueError("alto_solicitado debe ser positivo")
        if fps_solicitado is not None and fps_solicitado <= 0:
            raise ValueError("fps_solicitado debe ser positivo")
        self._abrir_captura = abrir_captura
        self._reintentos_para_reabrir = reintentos_para_reabrir
        self._ancho_solicitado = ancho_solicitado
        self._alto_solicitado = alto_solicitado
        self._fps_solicitado = fps_solicitado
        self._condicion = threading.Condition()
        self._frame = None
        self._secuencia = 0
        self._secuencia_entregada = 0
        self._instante_captura_ns: int | None = None
        self._instante_ns: int | None = None
        self._descartados = 0
        self._error: str | None = None
        self._parar = threading.Event()
        self._captura = None
        self._hilo = threading.Thread(
            target=self._bucle, daemon=True, name="lector-camara"
        )
        self._hilo.start()

    # -- estado ---------------------------------------------------------

    @property
    def secuencia(self) -> int:
        """Número de fotogramas leídos; sirve para detectar uno nuevo."""
        with self._condicion:
            return self._secuencia

    @property
    def error(self) -> str | None:
        with self._condicion:
            return self._error

    @property
    def descartados(self) -> int:
        """Fotogramas sobrescritos antes de que `nueva()` los entregara."""
        with self._condicion:
            return self._descartados

    @property
    def negociado(self) -> tuple[float, int, int] | None:
        """(fps, ancho, alto) negociados con la cámara, si se pueden leer."""
        with self._condicion:
            captura = self._captura
        if captura is None:
            return None
        try:
            fps = float(captura.get(cv2.CAP_PROP_FPS))
            ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
            alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
        except Exception:
            return None
        return (fps, ancho, alto) if fps > 0 and ancho > 0 and alto > 0 else None

    @property
    def instante_ns(self) -> int | None:
        """`monotonic_ns` de captura del último fotograma dado por `nueva()`.

        Es `None` hasta la primera entrega: correlaciona el fotograma con
        el instante en que se leyó, no con el (posterior) de procesado.
        """
        with self._condicion:
            return self._instante_ns

    # -- lectura --------------------------------------------------------

    def _abrir(self) -> bool:
        try:
            captura = self._abrir_captura()
        except Exception as error:  # p. ej. URL mal formada
            with self._condicion:
                self._error = f"no se pudo abrir la cámara: {error}"
            return False

        if captura is None or not captura.isOpened():
            if captura is not None:
                captura.release()
            with self._condicion:
                self._error = "no se pudo abrir la cámara"
            return False

        # Se intenta igualmente: si el backend lo admite, ayuda; si no, el
        # hilo lector ya evita la acumulación.
        try:
            captura.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass

        # Formato solicitado: set() no garantiza nada (1920x1080 puede
        # negociar a 1280x720); lo real se lee con get() en `negociado`.
        if self._ancho_solicitado or self._alto_solicitado or self._fps_solicitado:
            try:
                if self._ancho_solicitado:
                    captura.set(cv2.CAP_PROP_FRAME_WIDTH, self._ancho_solicitado)
                if self._alto_solicitado:
                    captura.set(cv2.CAP_PROP_FRAME_HEIGHT, self._alto_solicitado)
                if self._fps_solicitado:
                    captura.set(cv2.CAP_PROP_FPS, self._fps_solicitado)
            except cv2.error:
                pass

        self._captura = captura
        with self._condicion:
            self._error = None
        return True

    def _reiniciar(self) -> None:
        captura, self._captura = self._captura, None
        if captura is not None:
            captura.release()

    def _bucle(self) -> None:
        fallos = 0
        while not self._parar.is_set():
            if self._captura is None and not self._abrir():
                self._parar.wait(0.5)
                continue

            try:
                leida, frame = self._captura.read()
            except Exception as error:
                leida, frame = False, None
                with self._condicion:
                    self._error = f"lectura fallida: {error}"

            if not leida or frame is None:
                fallos += 1
                if fallos >= self._reintentos_para_reabrir:
                    fallos = 0
                    self._reiniciar()
                self._parar.wait(0.02)
                continue

            fallos = 0
            # El instante se toma al salir de read(), antes de pelear el
            # cerrojo: es lo más cerca de la captura que puede medir el lector.
            instante_captura_ns = time.monotonic_ns()
            with self._condicion:
                if (
                    self._frame is not None
                    and self._secuencia > self._secuencia_entregada
                ):
                    # El fotograma pendiente nunca se pidió: se descarta.
                    self._descartados += 1
                self._frame = frame
                self._instante_captura_ns = instante_captura_ns
                self._secuencia += 1
                self._error = None
                self._condicion.notify_all()

    def esperar_frame(self, timeout_s: float = 8.0):
        """Bloquea hasta el primer fotograma o hasta agotar el plazo."""
        limite = time.monotonic() + timeout_s
        with self._condicion:
            while self._frame is None:
                restante = limite - time.monotonic()
                if restante <= 0:
                    return None
                self._condicion.wait(restante)
            return self._frame

    def nueva(self, secuencia_vista: int):
        """Devuelve `(frame, secuencia)` solo si llegó uno posterior.

        Si no hay novedad devuelve `(None, secuencia_vista)`: así quien
        procesa no repite el mismo fotograma y el bucle del visor puede
        esperar al siguiente en vez de gastar GPU dos veces.
        """
        with self._condicion:
            if self._frame is None or self._secuencia == secuencia_vista:
                return None, secuencia_vista
            self._secuencia_entregada = self._secuencia
            self._instante_ns = self._instante_captura_ns
            return self._frame, self._secuencia

    def close(self) -> None:
        self._parar.set()
        self._hilo.join(timeout=2.0)
        captura, self._captura = self._captura, None
        if captura is not None:
            captura.release()


class LectorEnCola(LectorSinBuffer):
    """Como `LectorSinBuffer` pero entregando los fotogramas en orden.

    El lector sin buffer conserva solo el mas reciente: si quien procesa
    va lento, los intermedios se sobrescriben y la secuencia que ve el
    motor tiene huecos (en directo el tracking salta de ID). Esta version
    guarda una cola acotada y `siguiente()` entrega el mas viejo primero,
    con la semantica de `_leer_siguiente` en video: cada fotograma
    seleccionado llega exactamente una vez, en orden, con su instante de
    captura. Solo si la cola se llena (proceso sostenidamente mas lento
    que la camara) se descartan los mas viejos y se cuentan. La apertura,
    los reintentos y el cierre se heredan del lector sin buffer.
    """

    def __init__(
        self,
        abrir_captura,
        *,
        max_frames: int = 60,
        fps_objetivo: float | None = None,
        max_edad_ns: int | None = None,
        reintentos_para_reabrir: int = 30,
        ancho_solicitado: int | None = None,
        alto_solicitado: int | None = None,
        fps_solicitado: float | None = None,
    ) -> None:
        if max_frames <= 0:
            raise ValueError("max_frames debe ser positivo")
        if fps_objetivo is not None and fps_objetivo <= 0:
            raise ValueError("fps_objetivo debe ser positivo")
        if max_edad_ns is not None and max_edad_ns < 0:
            raise ValueError("max_edad_ns no puede ser negativo")
        # Campos propios ANTES de super().__init__(): el hilo arranca al
        # final del padre y su bucle (el de esta clase) ya los usa.
        self._cola: deque = deque()
        self._max_frames = int(max_frames)
        self._descartados_muestreo = 0
        self._descartados_edad = 0
        self._intervalo_muestra_ns = (
            int(round(1_000_000_000 / float(fps_objetivo)))
            if fps_objetivo
            else None
        )
        self._siguiente_muestra_ns: int | None = None
        self._max_edad_ns = int(max_edad_ns) if max_edad_ns else None
        super().__init__(
            abrir_captura,
            reintentos_para_reabrir=reintentos_para_reabrir,
            ancho_solicitado=ancho_solicitado,
            alto_solicitado=alto_solicitado,
            fps_solicitado=fps_solicitado,
        )

    @property
    def descartados(self) -> int:
        """Total: desborde de cola + muestreo previo + vencidos por edad."""
        with self._condicion:
            return (
                self._descartados
                + self._descartados_muestreo
                + self._descartados_edad
            )

    @property
    def descartes_por_causa(self) -> dict:
        """Descartes separados por causa: desborde, muestreo y edad."""
        with self._condicion:
            return {
                "desborde": self._descartados,
                "muestreo": self._descartados_muestreo,
                "edad": self._descartados_edad,
            }

    @property
    def profundidad(self) -> int:
        with self._condicion:
            return len(self._cola)

    def _bucle(self) -> None:
        fallos = 0
        while not self._parar.is_set():
            if self._captura is None and not self._abrir():
                self._parar.wait(0.5)
                continue
            try:
                leida, frame = self._captura.read()
            except Exception as error:
                leida, frame = False, None
                with self._condicion:
                    self._error = f"lectura fallida: {error}"
            if not leida or frame is None:
                fallos += 1
                if fallos >= self._reintentos_para_reabrir:
                    fallos = 0
                    self._reiniciar()
                self._parar.wait(0.02)
                continue
            fallos = 0
            instante_captura_ns = time.monotonic_ns()
            if self._intervalo_muestra_ns is not None:
                # Muestreo previo a encolar, por sello de captura: la cola
                # solo recibe los frames que la rejilla seleccionaría.
                if self._siguiente_muestra_ns is None:
                    self._siguiente_muestra_ns = instante_captura_ns
                if instante_captura_ns < self._siguiente_muestra_ns:
                    with self._condicion:
                        self._secuencia += 1
                        self._descartados_muestreo += 1
                    continue
                while self._siguiente_muestra_ns <= instante_captura_ns:
                    self._siguiente_muestra_ns += self._intervalo_muestra_ns
            with self._condicion:
                self._secuencia += 1
                self._cola.append((frame, self._secuencia, instante_captura_ns))
                while len(self._cola) > self._max_frames:
                    self._cola.popleft()  # el mas viejo nunca se pidio
                    self._descartados += 1
                self._error = None
                self._condicion.notify_all()

    def esperar_frame(self, timeout_s: float = 8.0):
        """Bloquea hasta el primer fotograma de la cola, sin consumirlo."""
        limite = time.monotonic() + timeout_s
        with self._condicion:
            while not self._cola:
                restante = limite - time.monotonic()
                if restante <= 0:
                    return None
                self._condicion.wait(restante)
            return self._cola[0][0]

    def siguiente(self):
        """Devuelve `(frame, secuencia, instante_ns)` del mas viejo, o sin datos."""
        with self._condicion:
            if self._max_edad_ns is not None:
                # Cota por edad al extraer: lo vencido se descarta y se
                # cuenta; el superviviente conserva su sello original.
                ahora_ns = time.monotonic_ns()
                while (
                    self._cola
                    and ahora_ns - self._cola[0][2] > self._max_edad_ns
                ):
                    self._cola.popleft()
                    self._descartados_edad += 1
            if not self._cola:
                return None, 0, None
            frame, secuencia, instante_ns = self._cola.popleft()
            self._instante_ns = instante_ns
            return frame, secuencia, instante_ns


@dataclass(frozen=True)
class ResultadoFrame:
    """Lo que produce un fotograma: detecciones, estado y temporizador."""

    detecciones: tuple[Detection, ...]
    observacion: Observation
    actualizacion: TimerUpdate


def criterios_geometria_desde_args(args) -> GeometryCriteria:
    """Criterios geométricos desde los argumentos comunes de los visores."""
    kconf = getattr(args, "kconf", 0.5)
    return GeometryCriteria(
        min_trunk_keypoint_conf=kconf,
        min_leg_keypoint_conf=kconf,
        box_aspect_min=getattr(args, "aspecto_min", 1.1),
        trunk_angle_max_deg=getattr(args, "angulo_max", 60.0),
        min_leg_extension_deg=getattr(args, "extension_min", 160.0),
        min_association_iou=getattr(args, "iou_min", 0.3),
    )


def cargar_config_bilateral(ruta: Path | None = None) -> dict:
    """Umbrales bilaterales experimentales: por defecto 35.0/0.4 si no se pasa un JSON."""
    if ruta is None:
        valores = {"tronco_min_deg": 35.0, "aspecto_min": 0.4}
    else:
        documento = json.loads(ruta.read_text(encoding="utf-8"))
        valores = documento.get("bilateral_sombra") or {}
    tronco = float(valores.get("tronco_min_deg", 35.0))
    aspecto = float(valores.get("aspecto_min", 0.4))
    if not (0.0 < tronco <= 90.0 and aspecto > 0.0):
        raise ValueError(f"configuración bilateral inválida: {valores!r}")
    return {"tronco_min_deg": tronco, "aspecto_min": aspecto}


class EvaluadorPermanenciaBilateral(GeometryEvaluator):
    """Variante experimental de los visores de prueba (bilateral_sombra_35_0.4).

    `FLOOR` si cualquier lado fiable muestra tronco ≥ umbral con aspecto ≥
    umbral (mismo criterio que la postura `LYING` del detector, por lado;
    umbrales por defecto 35/0,4). El resto de
    estados conserva la lógica original con los criterios de los visores
    (60°/1,1) como referencia. Ojo: esto acredita *horizontal persistente*;
    estar tumbado en cama o sofá también lo cumple — no es evidencia de
    suelo literal.
    """

    def __init__(self, criterios, *, tronco_min_deg=35.0, aspecto_min=0.4):
        super().__init__(criterios)
        self._tronco_min_deg = float(tronco_min_deg)
        self._aspecto_min = float(aspecto_min)

    def _postura(self, deteccion):
        rasgos = extract_pose_features(
            deteccion,
            confidence_threshold=self._criteria.min_trunk_keypoint_conf,
        )
        aspecto = rasgos.bbox_aspect_ratio
        if aspecto is not None and aspecto >= self._aspecto_min:
            for lado in (rasgos.left, rasgos.right):
                if (
                    lado.shoulder is not None
                    and lado.hip is not None
                    and lado.trunk_angle_deg is not None
                    and lado.trunk_angle_deg >= self._tronco_min_deg
                ):
                    return State.FLOOR, None
        return super()._postura(deteccion)


def crear_permanencia_multi(args, *, bilateral_sombra: bool = False) -> PermanenciaMultiTrack:
    """Gestor de permanencia por track con los parámetros de los visores.

    Por defecto usa el evaluador original (60°/1,1 de los argumentos). Con
    ``bilateral_sombra=True`` (solo visores de prueba) usa la variante
    bilateral experimental; ningún default de producción cambia.
    """
    if bilateral_sombra:
        config = cargar_config_bilateral()
        fabrica = functools.partial(
            EvaluadorPermanenciaBilateral,
            tronco_min_deg=config["tronco_min_deg"],
            aspecto_min=config["aspecto_min"],
        )
    else:
        fabrica = GeometryEvaluator
    return PermanenciaMultiTrack(
        criterios_geometria_desde_args(args),
        persistence_s=getattr(args, "persistencia_s", 3.0),
        rearm_s=getattr(args, "rearme_s", 2.0),
        max_gap_s=getattr(args, "max_gap_s", 0.5),
        tolerar_huecos=getattr(args, "tolerar_huecos", False),
        fabrica_evaluador=fabrica,
    )


class Procesador:
    """Pose + geometría + temporizador para una sesión de prueba.

    Comparte el adaptador de modelo entre vídeos, pero crea su propio
    temporizador: las sesiones no heredan acumulación.
    """

    def __init__(
        self,
        adaptador: PoseAdapter,
        *,
        sesion: str,
        conf: float,
        imgsz: int,
        dispositivo: str,
        kconf: float,
        aspecto_min: float,
        angulo_max: float,
        extension_min: float,
        iou_min: float,
        persistencia_s: float,
        rearme_s: float,
        max_gap_s: float,
        tolerar_huecos: bool = False,
    ) -> None:
        criterios = GeometryCriteria(
            min_trunk_keypoint_conf=kconf,
            min_leg_keypoint_conf=kconf,
            box_aspect_min=aspecto_min,
            trunk_angle_max_deg=angulo_max,
            min_leg_extension_deg=extension_min,
            min_association_iou=iou_min,
        )
        self._adaptador = adaptador
        self._geometria = GeometryEvaluator(criterios)
        self._temporizador = FloorTimer(
            persistence_s=persistencia_s,
            rearm_s=rearme_s,
            max_gap_s=max_gap_s,
            tolerar_huecos=tolerar_huecos,
        )
        self.sesion = sesion
        self._conf = conf
        self._imgsz = imgsz
        self._dispositivo = dispositivo

    def procesar(self, imagen: object, *, frame_id: int, event_ns: int) -> ResultadoFrame:
        paquete = FramePacket(
            frame_id=frame_id,
            event_ns=event_ns,
            received_ns=time.monotonic_ns(),
            image=imagen,
        )
        detecciones = self._adaptador.detect(
            paquete,
            conf=self._conf,
            imgsz=self._imgsz,
            device=self._dispositivo,
        )
        observacion = self._geometria.observe(
            event_ns=event_ns,
            session_id=self.sesion,
            detections=detecciones,
        )
        actualizacion = self._temporizador.update(observacion)
        return ResultadoFrame(detecciones, observacion, actualizacion)

    def reiniciar(self, sesion: str) -> None:
        """Empieza una vuelta nueva de un vídeo en bucle.

        La repetición no es una continuación de la caída anterior: se
        descartan la asociación y el temporizador para que el estado vuelva
        a IDLE y el aviso pueda repetirse en la siguiente vuelta.
        """
        self.sesion = sesion
        self._geometria.reset()
        self._temporizador.reset("vuelta del vídeo")


def _iou(
    caja_a: tuple[float, float, float, float],
    caja_b: tuple[float, float, float, float],
) -> float:
    """Intersección sobre unión de dos cajas, para no suavizar saltos."""
    x1 = max(caja_a[0], caja_b[0])
    y1 = max(caja_a[1], caja_b[1])
    x2 = min(caja_a[2], caja_b[2])
    y2 = min(caja_a[3], caja_b[3])
    interseccion = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if interseccion <= 0:
        return 0.0
    area_a = max(0.0, caja_a[2] - caja_a[0]) * max(0.0, caja_a[3] - caja_a[1])
    area_b = max(0.0, caja_b[2] - caja_b[0]) * max(0.0, caja_b[3] - caja_b[1])
    union = area_a + area_b - interseccion
    return interseccion / union if union > 0 else 0.0


class SuavizadorDibujo:
    """Estabiliza cajas y puntos **solo para dibujar**.

    El detector trabaja fotograma a fotograma, así que la caja oscila unos
    píxeles aunque la persona esté quieta. Se aplica una media exponencial a
    lo que se pinta; las reglas siguen recibiendo las detecciones originales.
    Si la caja salta a otra persona (IoU bajo) se descarta el historial para
    no arrastrar una caja fantasma.
    """

    def __init__(self, alfa: float = 0.45) -> None:
        if not 0.0 < alfa <= 1.0:
            raise ValueError("alfa debe estar en (0, 1]")
        self._alfa = alfa
        self._cajas: list[tuple[float, float, float, float]] = []
        self._puntos: list[list[tuple[float, float]]] = []

    def reiniciar(self) -> None:
        self._cajas = []
        self._puntos = []

    def suavizar(self, detecciones: tuple[Detection, ...]):
        """Devuelve (caja, [(x, y, confianza)]) listos para pintar."""
        if len(detecciones) != len(self._cajas):
            self._cajas = [tuple(float(v) for v in d.bbox) for d in detecciones]
            self._puntos = [
                [(punto.x, punto.y) for punto in deteccion.keypoints]
                for deteccion in detecciones
            ]
            return [
                (
                    caja,
                    [
                        (punto.x, punto.y, punto.confidence)
                        for punto in deteccion.keypoints
                    ],
                )
                for caja, deteccion in zip(self._cajas, detecciones)
            ]

        salida = []
        for indice, deteccion in enumerate(detecciones):
            nueva = tuple(float(v) for v in deteccion.bbox)
            anterior = self._cajas[indice]
            if _iou(anterior, nueva) < 0.2:
                caja = nueva
            else:
                caja = tuple(
                    (1.0 - self._alfa) * viejo + self._alfa * nuevo
                    for viejo, nuevo in zip(anterior, nueva)
                )
            self._cajas[indice] = caja

            puntos = []
            for punto_indice, punto in enumerate(deteccion.keypoints):
                viejo_x, viejo_y = self._puntos[indice][punto_indice]
                x = (1.0 - self._alfa) * viejo_x + self._alfa * punto.x
                y = (1.0 - self._alfa) * viejo_y + self._alfa * punto.y
                self._puntos[indice][punto_indice] = (x, y)
                puntos.append((x, y, punto.confidence))
            salida.append((caja, puntos))
        return salida


def _texto_estado(actualizacion: TimerUpdate) -> str:
    estado = actualizacion.status.value
    acreditado = actualizacion.credited_ns / 1e9
    return f"{estado}  {acreditado:5.1f} s en suelo"


def _postura_visible(track) -> Posture:
    """Postura estabilizada del track, con la instantánea como respaldo."""
    postura = track.stabilized_posture.posture
    if postura is Posture.UNKNOWN and track.raw_posture is not None:
        postura = track.raw_posture.posture
    return postura


def _nivel_alerta(
    *,
    fall_status: str | None = None,
    permanencia_alertada: bool = False,
    postura: str | None = None,
) -> str:
    """Nivel de presentación de un track, de más a menos grave.

    Precedencia: caída confirmada > evaluando > sin evidencia >
    permanencia > normal. Solo cambia color y texto; no toca ninguna
    condición del motor. La permanencia avisada nunca tapa un estado de
    caída ni la falta de evidencia.
    """
    if fall_status == "CONFIRMED":
        return "caida"
    if fall_status == "CANDIDATE":
        return "evaluando"
    if postura == "UNKNOWN":
        return "sin-evidencia"
    if permanencia_alertada:
        return "permanencia"
    return "normal"


def _nivel_de_track(track, permanencia) -> str:
    # Manda la postura estabilizada: un UNKNOWN estabilizado es falta de
    # evidencia aunque la instantánea concreta parezca conocida.
    return _nivel_alerta(
        fall_status=track.fall.status.value,
        permanencia_alertada=bool(
            permanencia is not None and permanencia.actualizacion.alerted
        ),
        postura=track.stabilized_posture.posture.value,
    )


def _nivel_de_resultado(resultado: ResultadoFrame) -> str:
    """Nivel sin tracks: solo distingue permanencia avisada y falta de evidencia."""
    return _nivel_alerta(
        permanencia_alertada=resultado.actualizacion.alerted,
        postura="UNKNOWN" if resultado.observacion.state is State.UNKNOWN else None,
    )


def dibujar_resultado(
    imagen,
    resultado: ResultadoFrame,
    *,
    fps: float,
    fuente: str,
    avisos: int,
    persistencia_s: float,
    kconf: float = 0.5,
    suavizador: SuavizadorDibujo | None = None,
    shadow_update=None,
    permanencia_por_track=None,
):
    """Dibuja caja, esqueleto y panel de estado sobre una copia del frame.

    Solo se pintan los puntos que la geometría considera fiables (`kconf`):
    dibujar los de baja confianza llenaba la imagen de puntos fuera del
    cuerpo. El grosor y el radio se escalan con el ancho para que el
    esqueleto se vea igual de bien en 320x240 y en 1280x720.
    """
    lienzo = imagen.copy()
    alto, ancho = lienzo.shape[:2]
    escala = max(0.6, min(2.0, ancho / 960))
    grosor_caja = max(2, round(2 * escala))
    grosor_hueso = max(2, round(3 * escala))
    radio = max(3, round(5 * escala))

    if suavizador is not None:
        dibujos = suavizador.suavizar(resultado.detecciones)
    else:
        dibujos = [
            (
                deteccion.bbox,
                [
                    (punto.x, punto.y, punto.confidence)
                    for punto in deteccion.keypoints
                ],
            )
            for deteccion in resultado.detecciones
        ]

    tracks_by_detection = (
        {id(track.detection): track for track in shadow_update.tracks}
        if shadow_update is not None
        else {}
    )
    for indice_dibujo, (caja, puntos) in enumerate(dibujos):
        x1, y1, x2, y2 = (int(valor) for valor in caja)
        track_origen = (
            tracks_by_detection.get(id(resultado.detecciones[indice_dibujo]))
            if indice_dibujo < len(resultado.detecciones)
            else None
        )
        permanencia_track = (
            permanencia_por_track.get(track_origen.track_id)
            if permanencia_por_track is not None and track_origen is not None
            else None
        )
        nivel = (
            _nivel_de_track(track_origen, permanencia_track)
            if track_origen is not None
            else _nivel_de_resultado(resultado)
        )
        color_deteccion = COLOR_POR_NIVEL[nivel]
        cv2.rectangle(lienzo, (x1, y1), (x2, y2), color_deteccion, grosor_caja)

        fiables = [confianza >= kconf for _, _, confianza in puntos]

        # Primero los huesos, con un borde oscuro para que se lean sobre
        # paredes claras y suelos abigarrados.
        for inicio, fin in ESQUELETO_COCO:
            if not (fiables[inicio] and fiables[fin]):
                continue
            punto_a = (int(puntos[inicio][0]), int(puntos[inicio][1]))
            punto_b = (int(puntos[fin][0]), int(puntos[fin][1]))
            cv2.line(
                lienzo,
                punto_a,
                punto_b,
                (0, 0, 0),
                grosor_hueso + 2,
                cv2.LINE_AA,
            )
            cv2.line(
                lienzo, punto_a, punto_b, color_deteccion, grosor_hueso, cv2.LINE_AA
            )

        # Después las articulaciones, para que queden por encima.
        for (x, y, _), fiable in zip(puntos, fiables):
            if not fiable:
                continue
            centro = (int(x), int(y))
            cv2.circle(
                lienzo, centro, radio + 1, (0, 0, 0), -1, cv2.LINE_AA
            )
            cv2.circle(lienzo, centro, radio, color_deteccion, -1, cv2.LINE_AA)

    if shadow_update is not None:
        for detection in resultado.detecciones:
            track = tracks_by_detection.get(id(detection))
            if track is None:
                continue
            postura = _postura_visible(track)
            permanencia_track = (
                permanencia_por_track.get(track.track_id)
                if permanencia_por_track is not None
                else None
            )
            nivel = _nivel_de_track(track, permanencia_track)
            label = f"ID {track.track_id} | {postura.value}"
            texto_caida = TEXTO_CAIDA_POR_NIVEL.get(nivel)
            if texto_caida:
                label += f" | {texto_caida}"
            x1, y1, _, _ = (int(value) for value in detection.bbox)
            escala_texto = max(0.5, min(1.0, min(ancho, alto) / 720))
            fuente_etiqueta = 0.48 * escala_texto
            origin_y = max(
                round(18 * escala_texto) + 6, y1 - round(8 * escala_texto)
            )
            color = COLOR_POR_NIVEL[nivel]
            (label_width, label_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, fuente_etiqueta, 1
            )
            etiqueta_x = max(0, min(x1, ancho - label_width - 6))
            cv2.rectangle(
                lienzo,
                (etiqueta_x, max(0, origin_y - label_height - 5)),
                (min(ancho, etiqueta_x + label_width + 6), origin_y + 4),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                lienzo,
                label,
                (etiqueta_x + 3, origin_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                fuente_etiqueta,
                color,
                1,
                cv2.LINE_AA,
            )

    # Panel de estado proporcional a la resolución: a 720p ocupa lo mismo
    # que siempre; en fotogramas pequeños se reduce (fuente, grosor y caja
    # medidos del texto) para no tapar a la persona. En vídeos bajos la
    # línea de detalle (avisos/umbral/motivo) se omite del vídeo: en la web
    # ya se muestra fuera, en las tarjetas de diagnóstico.
    escala_texto = max(0.5, min(1.0, min(ancho, alto) / 720))
    paso_linea = max(14, round(27 * escala_texto))
    margen = max(5, round(10 * escala_texto))
    # En modo multi-track el panel resume al track con más tiempo acreditado
    # (o ya alertado); el detalle por persona va en las etiquetas y tarjetas.
    actualizacion_panel = resultado.actualizacion
    observacion_panel = resultado.observacion
    texto_estado_panel = _texto_estado(actualizacion_panel)
    if permanencia_por_track:
        track_rep, resultado_rep = max(
            permanencia_por_track.items(),
            key=lambda elemento: (
                elemento[1].actualizacion.alerted,
                elemento[1].actualizacion.credited_ns,
            ),
        )
        actualizacion_panel = resultado_rep.actualizacion
        observacion_panel = resultado_rep.observacion
        texto_estado_panel = f"ID {track_rep} {_texto_estado(actualizacion_panel)}"
    if shadow_update is not None:
        niveles = [
            _nivel_de_track(
                track,
                permanencia_por_track.get(track.track_id)
                if permanencia_por_track is not None
                else None,
            )
            for track in shadow_update.tracks
        ]
        if "caida" in niveles:
            nivel_panel = "caida"
        elif "evaluando" in niveles:
            nivel_panel = "evaluando"
        elif "sin-evidencia" in niveles or (
            shadow_update.stabilized_posture.posture.value == "UNKNOWN"
        ):
            nivel_panel = "sin-evidencia"
        elif "permanencia" in niveles:
            nivel_panel = "permanencia"
        else:
            nivel_panel = "normal"
    else:
        nivel_panel = _nivel_de_resultado(resultado)
    color_panel = COLOR_POR_NIVEL[nivel_panel]
    lineas_panel = [
        (f"{fuente}  {fps:4.1f} fps", 0.6 * escala_texto, 1, BLANCO),
        (
            texto_estado_panel,
            0.7 * escala_texto,
            max(1, round(2 * escala_texto)),
            color_panel,
        ),
    ]
    motivo = resultado.observacion.reason
    detalle = f"motivo: {motivo}" if motivo else ""
    if alto >= 400:
        lineas_panel.append(
            (
                f"avisos: {avisos}   umbral: {persistencia_s:.0f} s   {detalle}",
                0.55 * escala_texto,
                1,
                BLANCO,
            )
        )
    # Aviso inmediato de suelo: se pinta en cuanto el fotograma actual
    # clasifica a la persona tumbada, sin esperar a la persistencia. Al
    # levantarse vuelve a CLEAR/UPRIGHT y el texto desaparece solo.
    if (
        observacion_panel.state is State.FLOOR
        and not actualizacion_panel.alerted
    ):
        acreditado = actualizacion_panel.credited_ns / 1e9
        lineas_panel.append(
            (
                f"PERMANENCIA EN SUELO  {acreditado:.1f} / {persistencia_s:.0f} s",
                0.6 * escala_texto,
                max(1, round(2 * escala_texto)),
                color_panel,
            )
        )
    # Estado actual en el propio vídeo (misma prioridad que el banner web):
    # una sola palabra grande derivada de los tracks de ESTE fotograma.
    if shadow_update is not None:
        tamanyo_nivel = {
            "caida": 0.85,
            "evaluando": 0.8,
            "permanencia": 0.75,
            "sin-evidencia": 0.7,
            "normal": 0.7,
        }[nivel_panel]
        lineas_panel.insert(
            0,
            (
                TEXTO_PANEL_POR_NIVEL[nivel_panel],
                tamanyo_nivel * escala_texto,
                2,
                color_panel,
            ),
        )
    anchura_panel = 0
    for texto, tamanyo, grosor, _color in lineas_panel:
        (ancho_texto, _), _ = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, tamanyo, grosor
        )
        anchura_panel = max(anchura_panel, ancho_texto)
    altura_panel = margen + paso_linea * len(lineas_panel) + round(6 * escala_texto)
    cv2.rectangle(
        lienzo, (0, 0), (min(ancho, anchura_panel + 2 * margen), altura_panel),
        (0, 0, 0), -1,
    )
    for indice, (texto, tamanyo, grosor, color_texto) in enumerate(lineas_panel):
        cv2.putText(
            lienzo,
            texto,
            (margen, margen + paso_linea * (indice + 1) - round(6 * escala_texto)),
            cv2.FONT_HERSHEY_SIMPLEX,
            tamanyo,
            color_texto,
            grosor,
            cv2.LINE_AA,
        )

    if actualizacion_panel.alert is not None:
        # La permanencia no es una caída: naranja salvo que ya haya una
        # caída confirmada, en cuyo caso manda el rojo.
        color_permanencia = ROJO if nivel_panel == "caida" else NARANJA
        texto = "PERMANENCIA EN SUELO"
        tamanyo_alerta = 1.0 * max(0.6, min(1.2, ancho / 1280))
        (ancho_texto, _), _ = cv2.getTextSize(
            texto, cv2.FONT_HERSHEY_SIMPLEX, tamanyo_alerta, 3
        )
        cv2.putText(
            lienzo,
            texto,
            ((ancho - ancho_texto) // 2, max(altura_panel + 24, round(150 * escala_texto))),
            cv2.FONT_HERSHEY_SIMPLEX,
            tamanyo_alerta,
            color_permanencia,
            3,
            cv2.LINE_AA,
        )
    return lienzo


def aviso_de_salida(sin_ventana: bool) -> None:
    if not sin_ventana:
        print("  pulsa 'q' o ESC en la ventana para terminar")
