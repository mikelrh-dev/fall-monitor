"""Visor web local para probar la cadena con vídeos, sin consola.

Arranca un servidor en `127.0.0.1` por defecto (o en `0.0.0.0` con `--host`
para verlo desde otro dispositivo de la red local), procesa el vídeo elegido
con la pose y sirve el fotograma anotado como stream MJPEG. La página permite
pasar al vídeo anterior o siguiente, elegirlo en la lista y pausar.

No es el runtime evaluado: usa umbrales provisionales y un suelo de
fotograma completo. No graba vídeo ni escribe ficheros.

Uso, desde la raíz del repo:

    python fallmonitor/scripts/probar_web.py --pesos models/pesos/yolo26s-pose.pt

Después abre http://127.0.0.1:8765 en el navegador.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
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
    LectorEnCola,
    LectorSinBuffer,
    Procesador,
    RegistroMetricas,
    SuavizadorDibujo,
    agregar_argumentos_comunes,
    crear_permanencia_multi,
    dibujar_resultado,
)
from motor_prueba import PERFIL_POR_DEFECTO, PERFILES, crear_motor_prueba
from visor_comun import _read_event_cache
from diagnostico_sombra import serializar_diagnostico
from fallmonitor.contracts import Detection, Keypoint, Observation, State
from fallmonitor.reglas.permanencia import TimerUpdate

import cv2

from fallmonitor.contracts import State

PAGINA = RAIZ_ENTREGA / "assets" / "web" / "prueba.html"
DIRECTORIO_VIDEOS = RAIZ_ENTREGA / "assets" / "videos"
DIAGNOSTICO_CSV = RAIZ_ENTREGA / "data" / "manifests" / "diagnostico_train.csv"
CACHE_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
# Modo cacheado15 (H6): cache derivada entera <=30 FPS (f2d423dc...), mismos
# eventos train que el replay H6; imagenes desde los videos originales.
# La caché no se entrega (202 MB locales); si falta, el modo avisa y sale.
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
CACHE15_ROOT = (RAIZ_ENTREGA / "experiments/h6_alta_frecuencia/cache15"
                / CACHE15_ID / "train")
MANIFIESTO670 = (RAIZ_ENTREGA / "data" / "manifests"
                 / "manifest_train670.csv")


def _detection_from_record(record):
    """Convierte un registro cacheado a Detection (mismo criterio que evaluar)."""
    return Detection(
        bbox=tuple(record["bbox_xyxy"]),
        confidence=record["confidence"],
        keypoints=tuple(Keypoint(x=pt[0], y=pt[1], confidence=pt[2]) for pt in record["keypoints"]),
    )


def cargar_eventos_cache(manifiesto=DIAGNOSTICO_CSV):
    """Lee el manifiesto de diagnóstico (train, 40 eventos) en streaming ligero.

    No abre vídeos ni JPEGs: solo devuelve rutas y metadatos por evento.
    `carpeta_temporal`, `ruta_cache` y `video_local` se resuelven contra
    `RAIZ_ENTREGA` si son relativas, para que el manifiesto sea portable.
    """
    eventos = []
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            def _ruta(columna):
                valor = Path(row.get(columna, "")) if row.get(columna) else Path("")
                return valor if valor.is_absolute() else RAIZ_ENTREGA / valor
            eventos.append({
                "event_id": row.get("event_id", ""),
                "dataset": row.get("dataset", ""),
                "stratum": row.get("stratum", ""),
                "label": row.get("label", ""),
                "subject": row.get("subject", ""),
                "group": row.get("group", ""),
                "camara_o_vista": row.get("camara_o_vista", ""),
                "carpeta_temporal": _ruta("carpeta_temporal"),
                "ruta_cache": _ruta("ruta_cache"),
                "video_local": _ruta("video_local"),
                "estado_cache": row.get("estado_cache", ""),
                "notas": row.get("notas", ""),
            })
    if not eventos:
        raise ValueError(f"manifiesto vacío: {manifiesto}")
    return eventos


def cargar_eventos_cache15(manifiesto=None):
    """Eventos train (670) para el modo cacheado15: predicciones de la cache
    derivada f2d423dc y video original por evento (sin extraccion nueva).
    Falla cerrado si falta cualquier fuente: nunca mezcla con otra cache."""
    manifiesto = manifiesto or MANIFIESTO670
    from fallmonitor.experimentacion.predicciones import load_video_events
    resueltos = {e["event_id"]: e for e in load_video_events(
        RAIZ_ENTREGA / "data/manifests/splits_v4.csv",
        RAIZ_ENTREGA.parent / "pose-fall-monitor" / "data",
        split="train",
        event_allowlist_path=RAIZ_ENTREGA / "data/manifests/keypoints_l1280_split_v4.csv")}
    eventos = []
    with open(manifiesto, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            evento_id = row["event_id"]
            ruta_cache = (CACHE15_ROOT / row["dataset"] / row["group"]
                          / f"{evento_id}.jsonl")
            if not ruta_cache.is_file():
                raise ValueError(f"cache15 ausente: {ruta_cache}")
            resuelto = resueltos.get(evento_id)
            if resuelto is None or resuelto.get("video_path") is None:
                raise ValueError(f"sin video original para {evento_id}")
            eventos.append({
                "event_id": evento_id,
                "dataset": row["dataset"],
                "label": row["label"],
                "subject": row["subject"],
                "group": row["group"],
                "stratum": "cache15_h6",
                "camara_o_vista": "",
                "carpeta_temporal": Path(""),
                "ruta_cache": ruta_cache,
                "video_path": str(resuelto["video_path"]),
                "video_local": Path(""),
                "estado_cache": "cache15",
                "notas": "",
            })
    if not eventos:
        raise ValueError("manifiesto cache15 vacío")
    return eventos


def cargar_videos_del_manifiesto(manifiesto=DIAGNOSTICO_CSV):
    """Rutas `video_local` del manifiesto resueltas desde la raíz del repo.

    Devuelve solo las que existen, en el orden del manifiesto. Es la lista
    de los 40 vídeos seleccionados materializados en `assets/videos/`.
    """
    rutas = []
    with open(manifiesto, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            valor = (row.get("video_local") or "").strip()
            if not valor:
                continue
            ruta = Path(valor)
            if not ruta.is_absolute():
                ruta = RAIZ_ENTREGA / ruta
            if ruta.is_file():
                rutas.append(ruta)
    return rutas


def _iter_cache_frames(ruta_cache, cache_id=CACHE_ID):
    """Valida la caché con el lector de evaluación y devuelve {ts: (índice, dets)}.

    Reutiliza `visor_comun._read_event_cache`: rechaza cachés
    incompletas o truncadas (sin marcador `complete`), con recuento de
    fotogramas inconsistente o de otro split/caché. No repara nada: el
    error se propaga para mostrarse antes de reproducir.
    """
    header, registros = _read_event_cache(
        Path(ruta_cache), cache_id=cache_id, split="train"
    )
    frames = {}
    for rec in registros:
        dets = tuple(
            _detection_from_record(r) for r in (rec.get("detections") or [])
        )
        frames[int(rec["timestamp_ns"])] = (int(rec["frame_index"]), dets)
    return header, frames


def _origen_resultado(hay_tracks_multi: bool, *, es_cacheado: bool) -> str:
    """Origen del resultado visible: multi-track, respaldo legacy o sin track.

    Solo clasifica la fuente del resumen mostrado; no decide nada del motor.
    """
    if hay_tracks_multi:
        return "multi_track"
    return "sin_track_elegible" if es_cacheado else "legacy_single_track"


def _leer_manifest_temporal(carpeta):
    """Devuelve {timestamp_ns: nombre_imagen} del manifiesto temporal del evento."""
    manifiesto = carpeta / "manifest.jsonl"
    imagenes = {}
    with open(manifiesto, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("type") == "frame":
                imagenes[int(rec["timestamp_ns"])] = rec["image"]
    return imagenes



class RitmoReproduccion:
    """Cadencia de visualización separada del coste de procesado.

    `programar` fija el instante objetivo del siguiente fotograma a partir del
    delta temporal de la fuente. Si el procesado ya llegó tarde, la deuda se
    descarta (`max(..., ahora)`) en vez de acumular una ráfaga de recuperación:
    nunca se duerme de más ni se intenta "recuperar" tiempo perdido.
    """

    def __init__(self, reloj=time.perf_counter) -> None:
        self._reloj = reloj
        self._objetivo = reloj()

    def reiniciar(self) -> None:
        self._objetivo = self._reloj()

    def programar(self, delta_s: float) -> None:
        ahora = self._reloj()
        self._objetivo = max(self._objetivo + max(0.0, delta_s), ahora)

    def espera(self) -> float:
        return max(0.0, self._objetivo - self._reloj())


def _pos_msec_lectura(captura) -> float | None:
    """`CAP_PROP_POS_MSEC` del puntero de lectura, o `None` si no se puede.

    Se consulta *antes* de `read()`: el puntero apunta al fotograma que se
    va a decodificar, así que su posición es el timestamp de ese fotograma
    y no el del siguiente. Un backend que no lo exponga devuelve algo
    inválido aquí y el muestreador cae al índice de fotograma.
    """
    try:
        valor = captura.get(cv2.CAP_PROP_POS_MSEC)
    except Exception:
        return None
    return valor


class _MuestreadorVideo:
    """Selecciona fotogramas en la rejilla temporal (15 FPS por defecto) al leer.

    Replica la semántica de `sampled_frames`
    (`fallmonitor.experimentacion.predicciones`): el primer fotograma en o
    tras cada instante de la rejilla se selecciona y la rejilla avanza
    hasta superar su timestamp. No interpola ningún fotograma.

    El timestamp de cada fotograma decodificado es `CAP_PROP_POS_MSEC`
    (consultado antes de leer) mientras sea finito, no negativo y
    estrictamente creciente; en otro caso, el índice del fotograma
    decodificado dividido entre el fps del vídeo. Cambiar de fuente a
    mitad de vídeo nunca hace retroceder el timestamp: si el respaldo
    quedara por detrás del último valor, se suma un intervalo de vídeo.
    """

    def __init__(self, fps_video: float, fps_objetivo: float = 15.0) -> None:
        try:
            fps = float(fps_video)
        except (TypeError, ValueError):
            fps = 0.0
        self._fps_video = fps if math.isfinite(fps) and fps > 0 else 25.0
        # Rejilla racional exacta: el paso flotante acumulaba deriva y
        # seleccionaba de más en bordes exactos (mismo defecto que en H6).
        from fractions import Fraction
        self._intervalo_ns = Fraction(1_000_000_000, 1) / Fraction(str(fps_objetivo))
        self._siguiente_ns = Fraction(0)
        self.reiniciar()

    def reiniciar(self) -> None:
        """Vuelta nueva de vídeo: rejilla e índice vuelven a cero."""
        from fractions import Fraction
        self._siguiente_ns = Fraction(0)
        self.seleccionados = 0
        self._indice = 0
        self._ultimo_ts_ns: int | None = None

    def _respaldo_ns(self, indice: int) -> int:
        ts_ns = int(round(indice / self._fps_video * 1_000_000_000))
        if self._ultimo_ts_ns is not None and ts_ns <= self._ultimo_ts_ns:
            ts_ns = self._ultimo_ts_ns + int(
                round(1_000_000_000 / self._fps_video)
            )
        return ts_ns

    def considerar(self, pos_msec) -> tuple[bool, int]:
        """Decide si el fotograma recién leído entra; devuelve su timestamp."""
        indice = self._indice
        self._indice += 1
        ts_ns: int | None = None
        if pos_msec is not None:
            try:
                valor = float(pos_msec)
            except (TypeError, ValueError):
                valor = None
            if valor is not None and math.isfinite(valor) and valor >= 0:
                candidato = int(round(valor * 1_000_000))
                if self._ultimo_ts_ns is None or candidato > self._ultimo_ts_ns:
                    ts_ns = candidato
        if ts_ns is None:
            ts_ns = self._respaldo_ns(indice)
        self._ultimo_ts_ns = ts_ns
        from fractions import Fraction
        seleccionado = Fraction(ts_ns) + Fraction(1, 2) >= self._siguiente_ns
        if seleccionado:
            self.seleccionados += 1
            while self._siguiente_ns <= ts_ns:
                self._siguiente_ns += self._intervalo_ns
        return seleccionado, ts_ns


def _evento_ns_camara(instante_captura_ns, origen_ns: int) -> int | None:
    """Rebasa el sello de captura de cámara al origen del vídeo web.

    El resto de modos del visor web usa timestamps relativos al inicio del
    vídeo (segundos de vídeo en alertas y diagnóstico); el sello del lector
    es absoluto (`monotonic_ns`), así que el origen debe ser también un
    `monotonic_ns` tomado al abrir la fuente. Ojo: en Windows
    `monotonic_ns` y `perf_counter` no comparten origen (pueden diferir
    en segundos), y mezclarlos desplazaría todo el timeline de la cámara.
    Un fotograma capturado justo antes de fijar el origen da 0.
    """
    if instante_captura_ns is None:
        return None
    return max(0, int(instante_captura_ns) - int(origen_ns))


def _fuente_camara(args) -> str | int | None:
    """Fuente de camara en directo: URL (--camara) o indice local, o None.

    El indice 0 es una fuente valida aunque sea falsy; por eso el modo
    camara se comprueba siempre con `is not None`, nunca por veracidad.
    """
    if getattr(args, "camara", None):
        return args.camara
    return getattr(args, "camara_indice", None)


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
        camara: str | int | None = None,
        eventos_cache=None,
        cacheado15: bool = False,
    ) -> None:
        if not rutas:
            raise ValueError("no hay vídeos para reproducir")
        self._rutas = rutas
        self._camara = camara
        self._adaptador = adaptador
        self._eventos_cache = eventos_cache
        self._cacheado15 = cacheado15
        self._cache15_meta: dict | None = None
        self._captura15 = None
        self._ultimo_idx15 = -1
        self._frame15 = None
        self._cache_frames = None
        self._cache_ts = []
        self._cache_pos = 0
        self._cache_imagenes = {}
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
        self._permanencia_multi = None
        self._permanencia_tracks: dict = {}
        self._frame = None
        self._ancho = 0
        self._alto = 0
        self._frame_id = 0
        self._instante_s = 0.0
        self._fps_video = 25.0
        # Muestreo 8 FPS del vídeo en inferencia y timestamp del fotograma
        # ya seleccionado y pendiente de procesar (`None` en caché/cámara).
        self._muestreador: _MuestreadorVideo | None = None
        # Misma rejilla temporal para la camara web (ver _seleccionar_frame_camara).
        self._muestreador_camara: _MuestreadorVideo | None = None
        self._ts_video_ns: int | None = None
        self._avisos = 0
        self._avisos_caida = 0
        self._avisos_permanencia = 0
        self._alerta_caida_activa: set[int] = set()
        self._alerta_permanencia_activa: set[int] = set()
        self._origen_resultado = "iniciando"
        self._estado = "INICIANDO"
        self._motivo: str | None = None
        self._acreditado_s = 0.0
        # Postura del último fotograma: permite avisar la horizontal al
        # instante, sin esperar a que venza la persistencia.
        self._en_suelo = False
        # Diagnóstico solo de cámara: sin esto, un contador que no sube no
        # distingue un hueco de reloj de una asociación rota o de una postura
        # que el modelo no considera suelo.
        self._ultimo_evento_ns: int | None = None
        self._firma_diagnostico: tuple | None = None
        self._ultimo_jpeg: bytes | None = None
        # El procesado siempre consume todas las observaciones; este ritmo solo
        # decide cuánto esperar para que la visualización avance a 1x.
        self._ritmo = RitmoReproduccion()
        self._inicio_video_ns = time.monotonic_ns()
        self._inicio_medida = time.perf_counter()
        self._frames_medidos = 0
        self._fps_proceso = 0.0
        # Registro de avisos con el veredicto del operador. Vive en memoria: el
        # visor no escribe ficheros. Cada entrada es un aviso, no un estado.
        self._alertas: list[dict] = []
        self._siguiente_alerta = 0
        # Worker único de cámara: la inferencia no depende de que un
        # cliente pida frames del stream (ver _bucle_camara).
        self._hilo_camara = None
        self._parar_camara = threading.Event()
        self._registro_metricas = RegistroMetricas(
            getattr(args, "log_metricas", None))
        self._ultimo_evento_log_ns: int | None = None
        self._abrir(0)

    # -- estado -----------------------------------------------------------

    @property
    def total(self) -> int:
        return len(self._rutas)

    @property
    def nombre_fuente(self) -> str:
        """Etiqueta que se pinta sobre el vídeo y en la página."""
        if self._camara is not None:
            return "Webcam local" if isinstance(self._camara, int) else "IP Webcam"
        if self._eventos_cache:
            return self._eventos_cache[self._indice]["event_id"]
        return self._rutas[self._indice].name

    def nombres(self) -> list[str]:
        if self._eventos_cache:
            return [e["event_id"] for e in self._eventos_cache]
        return [ruta.name for ruta in self._rutas]

    def eventos(self):
        return self._eventos_cache or []

    @property
    def total_eventos(self):
        return len(self._eventos_cache) if self._eventos_cache else self.total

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
                "avisos_caida": self._avisos_caida,
                "avisos_permanencia": self._avisos_permanencia,
                "descartados_camara": (
                    getattr(self._lector, "descartados", 0)
                    if self._lector is not None
                    else 0
                ),
                "origen_resultado": self._origen_resultado,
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
                "modo_cacheado": self._eventos_cache is not None,
                "cache15": (getattr(self, "_cache15_meta", None)
                            if getattr(self, "_cacheado15", False) else None),
                "perfil_cargado": getattr(
                    getattr(self, "_args", None), "perfil", PERFIL_POR_DEFECTO),
                "modelo_pesos": str(
                    getattr(getattr(self, "_args", None), "pesos", "") or ""),
                "imgsz": getattr(getattr(self, "_args", None), "imgsz", 1280),
                "conf_inferencia": getattr(
                    getattr(self, "_args", None), "conf", 0.25),
                "dispositivo": getattr(
                    getattr(self, "_args", None), "dispositivo", None),
                "fps_objetivo": float(getattr(self._args, "fps_objetivo", 15.0)),
                "fps_seleccion": (
                    round(self._muestreador.seleccionados / self._instante_s, 2)
                    if getattr(self, "_muestreador", None) is not None
                    and self._instante_s > 0.5 else None),
                "permanencia_tracks": [
                    {
                        "track_id": track_id,
                        "estado": resultado.actualizacion.status.value,
                        "acreditado_s": round(
                            resultado.actualizacion.credited_ns / 1e9, 3
                        ),
                        "suelo": resultado.observacion.state.value == "FLOOR",
                        "motivo": resultado.observacion.reason
                        or resultado.actualizacion.reason,
                    }
                    for track_id, resultado in sorted(
                        self._permanencia_tracks.items()
                    )
                ],
                "evento": (
                    {
                        k: str(v)
                        for k, v in self._eventos_cache[self._indice].items()
                        if k not in ("carpeta_temporal", "ruta_cache", "video_local", "video_path")
                    }
                    if self._eventos_cache and self._indice < len(self._eventos_cache)
                    else None
                ),
                "eventos": ([{k: str(v) for k, v in e.items() if k not in ("carpeta_temporal","ruta_cache","video_local")} for e in self._eventos_cache] if self._eventos_cache else []),
            }

    # -- ciclo de vida ----------------------------------------------------

    def _cerrar_captura(self) -> None:
        # Primero el worker: sin él, nadie debe seguir procesando frames
        # de la fuente que se está cerrando.
        parar = getattr(self, "_parar_camara", None)
        hilo = getattr(self, "_hilo_camara", None)
        if parar is not None:
            parar.set()
        if (
            hilo is not None
            and hilo.is_alive()
            and hilo is not threading.current_thread()
        ):
            hilo.join(timeout=2.0)
        self._hilo_camara = None
        if self._captura is not None:
            self._captura.release()
            self._captura = None
        if getattr(self, "_captura15", None) is not None:
            self._captura15.release()
            self._captura15 = None
        self._ultimo_idx15 = -1
        self._frame15 = None
        if self._lector is not None:
            self._lector.close()
            self._lector = None

    def _abrir(self, indice: int) -> None:
        self._cerrar_captura()
        if self._eventos_cache:
            self._indice = indice % len(self._eventos_cache)
            self._abrir_cacheado(self._eventos_cache[self._indice])
            return
        self._indice = indice % len(self._rutas)
        ruta = self._rutas[self._indice]
        self._secuencia_vista = 0
        self._muestreador = None
        self._muestreador_camara = None
        self._ts_video_ns = None
        ts_inicial_ns: int | None = None

        if self._camara is not None:
            # Origen ANTES de abrir el lector: los frames ya en cola al
            # fijarlo despues quedaban clampados a 0 repetido.
            self._inicio_video_ns = time.monotonic_ns()
            # La cámara se lee en su propio hilo a una cola acotada en
            # orden: con FFMPEG el búfer no se puede limitar, pero entregar
            # cada seleccionado una sola vez (como en video) evita los
            # huecos de secuencia que el descarte por sobrescritura metia
            # en el tracking. Si el proceso no da abasto, la cola descarta
            # los mas viejos y los cuenta en vez de retrasarse sin limite.
            lector = LectorEnCola(
                lambda: cv2.VideoCapture(self._camara),
                max_frames=60,
                fps_objetivo=float(
                    getattr(self._args, "fps_objetivo", 15.0) or 15.0),
                max_edad_ns=(
                    int(getattr(self._args, "max_edad_cola_ms", 200) or 0)
                    * 1_000_000 or None),
                ancho_solicitado=1280,
                alto_solicitado=720,
                fps_solicitado=30.0,
            )
            frame = lector.esperar_frame(8.0)
            if frame is None:
                lector.close()
                raise RuntimeError(self._mensaje_apertura())
            self._lector = lector
            _negociado = lector.negociado
            fps = (
                _negociado[0]
                if _negociado and _negociado[0] > 0
                else 25.0
            )
        else:
            captura = cv2.VideoCapture(str(ruta))
            if not captura.isOpened():
                captura.release()
                raise RuntimeError(self._mensaje_apertura())

            pos_msec_inicial = _pos_msec_lectura(captura)
            leida, frame = captura.read()
            if not leida or frame is None:
                captura.release()
                raise RuntimeError(self._mensaje_apertura())
            self._captura = captura
            fps = captura.get(cv2.CAP_PROP_FPS)
            if not fps or fps <= 0 or fps > 240:
                fps = 25.0
            # El primer fotograma ya leído pasa por la misma rejilla que el
            # resto: con la rejilla en cero siempre entra (su ts es >= 0) y
            # queda fijado el timestamp de origen del vídeo.
            self._muestreador = _MuestreadorVideo(
                fps_video=fps,
                fps_objetivo=float(getattr(self._args, "fps_objetivo", 15.0) or 15.0))
            _seleccionado, ts_inicial_ns = self._muestreador.considerar(
                pos_msec_inicial
            )

        alto, ancho = frame.shape[:2]

        self._inicio_video = time.perf_counter()
        # Mismo reloj que el sello de captura de la cámara (monotonic_ns):
        # es el origen al que se rebasa ese sello en modo cámara. En modo
        # camara ya se fijo antes de abrir el lector (ver _abrir); no se
        # pisa para no clampar a 0 los frames ya capturados.
        if self._camara is None:
            self._inicio_video_ns = time.monotonic_ns()
        self._fps_video = fps
        self._ritmo.reiniciar()
        self._ancho = ancho
        self._alto = alto
        self._frame = frame
        self._diagnostico_sombra = None
        self._frame_id = 0
        self._ts_video_ns = ts_inicial_ns
        self._instante_s = ts_inicial_ns / 1e9 if ts_inicial_ns is not None else 0.0
        self._vueltas = 0
        self._sesion_base = (
            "web-camara" if self._camara is not None else f"web-{ruta.stem}"
        )
        self._reiniciar_alertas()
        self._origen_resultado = "iniciando"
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
        perfil = getattr(self._args, "perfil", PERFIL_POR_DEFECTO)
        # El default conserva la llamada histórica sin argumentos; solo una
        # elección explícita de otra candidata pasa el nombre a la factoría.
        self._motor_sombra = (
            crear_motor_prueba()
            if perfil == PERFIL_POR_DEFECTO
            else crear_motor_prueba(perfil=perfil)
        )
        self._permanencia_multi = crear_permanencia_multi(self._args, bilateral_sombra=True)
        self._permanencia_tracks = {}
        if self._camara is not None:
            self._iniciar_hilo_camara()

    def _leer_frame_cache15(self, frame_index: int):
        """Lee el fotograma original por índice (secuencial o con seek)."""
        captura = self._captura15
        if captura is None:
            return None
        if frame_index == self._ultimo_idx15:
            return self._frame15
        if frame_index != self._ultimo_idx15 + 1:
            captura.set(cv2.CAP_PROP_POS_FRAMES, float(frame_index))
            self._ultimo_idx15 = frame_index - 1
        leida, frame = captura.read()
        if not leida or frame is None:
            return None
        self._ultimo_idx15 = frame_index
        self._frame15 = frame
        return frame

    def _abrir_cacheado(self, evento) -> None:
        """Prepara un evento cacheado: JPEGs del temporal + detecciones de caché.

        No carga YOLO. Los fotogramas se sirven desde el dataset temporal
        (8 FPS) sincronizados por timestamp_ns con frame_index de la caché.
        """
        # cargar en memoria solo este evento (bajo consumo: tip. <500 frames)
        try:
            if self._cacheado15:
                _header, frames = _iter_cache_frames(
                    evento["ruta_cache"], cache_id=CACHE15_ID)
                imagenes = {}
            else:
                _header, frames = _iter_cache_frames(evento["ruta_cache"])
                imagenes = _leer_manifest_temporal(evento["carpeta_temporal"])
        except (ValueError, OSError, KeyError) as error:
            raise RuntimeError(
                f"caché no válida para {evento['event_id']}: {error}"
            ) from error
        self._cache_frames = frames
        self._cache_imagenes = imagenes
        self._cache_ts = sorted(frames.keys())
        self._cache_pos = 0
        self._secuencia_vista = 0
        if self._cacheado15:
            settings = _header.get("settings") or {}
            dts = sorted(b - a for a, b in zip(self._cache_ts, self._cache_ts[1:]) if b > a)
            mediana_dt = dts[len(dts) // 2] if dts else 0
            fps_efectivo = round(1e9 / mediana_dt, 2) if mediana_dt else None
            self._cache15_meta = {
                "cache_id": CACHE15_ID,
                "weights_sha256": settings.get("weights_sha256"),
                "conf_inferencia": settings.get("confidence"),
                "imgsz": settings.get("imgsz"),
                "fps_efectivo": fps_efectivo,
                "perfil": getattr(self._args, "perfil", PERFIL_POR_DEFECTO),
            }
            self._fps_video = fps_efectivo or 15.0
            self._captura15 = cv2.VideoCapture(str(evento["video_path"]))
            if not self._captura15.isOpened():
                self._captura15.release()
                self._captura15 = None
                raise RuntimeError(
                    f"sin vídeo original para {evento['event_id']}: "
                    f"{evento.get('video_path')}")
            primero = (self._leer_frame_cache15(frames[self._cache_ts[0]][0])
                       if self._cache_ts else None)
        else:
            self._cache15_meta = None
            # Ruta cacheada clásica: régimen histórico a 8 FPS (no el de 15 del visor).
            self._fps_video = 8.0
            # primer fotograma para tamaño
            primero = None
            if self._cache_ts:
                nombre = imagenes.get(self._cache_ts[0])
                if nombre:
                    primero = cv2.imread(str(evento["carpeta_temporal"] / nombre))
        if primero is None:
            raise RuntimeError(f"sin fotogramas temporales para {evento['event_id']}")
        alto, ancho = primero.shape[:2]
        self._ancho = ancho; self._alto = alto
        self._frame = primero
        self._captura = None; self._lector = None; self._procesador = None
        self._muestreador = None; self._ts_video_ns = None
        self._diagnostico_sombra = None; self._frame_id = 0; self._instante_s = 0.0
        self._vueltas = 0
        self._sesion_base = f"cache-{evento['event_id']}"
        self._reiniciar_alertas(); self._estado = "INICIANDO"; self._motivo = None
        self._origen_resultado = "iniciando"
        self._acreditado_s = 0.0; self._en_suelo = False
        self._ultimo_evento_ns = None; self._firma_diagnostico = None
        self._ultimo_jpeg = None; self._error = None
        self._inicio_medida = time.perf_counter(); self._frames_medidos = 0; self._fps_proceso = 0.0
        self._suavizador.reiniciar()
        self._inicio_video = time.perf_counter()
        self._inicio_video_ns = time.monotonic_ns()
        self._ritmo.reiniciar()
        perfil = getattr(self._args, "perfil", PERFIL_POR_DEFECTO)
        self._motor_sombra = (
            crear_motor_prueba()
            if perfil == PERFIL_POR_DEFECTO
            else crear_motor_prueba(perfil=perfil)
        )
        # Permanencia por track en modo cacheado: un GeometryEvaluator +
        # FloorTimer por identificador del multi-track, alimentados con las
        # detecciones cacheadas (sin YOLO) y solo desde la geometría de cada
        # detección. Independiente del detector de caídas: nunca se convierte
        # LYING/CONFIRMED en FLOOR ni se abona tiempo sin observar al track.
        self._permanencia_multi = crear_permanencia_multi(self._args, bilateral_sombra=True)
        self._permanencia_tracks = {}
        kconf = self._motor_sombra._confidence_threshold

    def _mensaje_apertura(self) -> str:
        if self._camara is not None:
            if isinstance(self._camara, int):
                return (
                    "no se pudo abrir la webcam local: revisa que el índice "
                    "sea correcto y que ninguna otra aplicación la esté usando"
                )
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
            if self._camara is not None:
                return
            self._pausado = True
            self._paso_pendiente = True

    def intervalo_stream(self) -> float:
        """Espera restante para mostrar el siguiente fotograma.

        En vídeo y caché la cadencia la marcan los timestamps de la fuente: el
        procesado ya consumió su tiempo y aquí solo se completa lo que falte.
        Si el procesado fue más lento que la fuente, devuelve 0 (sin esperas
        añadidas). En cámara manda el reloj real.
        """
        with self._lock:
            if self._pausado:
                return 0.15
            if self._camara is not None:
                return 0.01
            return self._ritmo.espera()

    # -- fotogramas -------------------------------------------------------

    def _reiniciar_alertas(self) -> None:
        """Limpia contadores e historial de alertas (nuevo vídeo o vuelta)."""
        self._alertas = []
        self._siguiente_alerta = 0
        self._avisos = 0
        self._avisos_caida = 0
        self._avisos_permanencia = 0
        self._alerta_caida_activa = set()
        self._alerta_permanencia_activa = set()

    def _registrar_alerta(
        self, event_ns: int, *, tipo: str = "caida", track_id=None, estado=None
    ) -> None:
        """Apunta un aviso (caída o permanencia) para que el operador lo juzgue."""
        self._alertas.append(
            {
                "id": self._siguiente_alerta,
                "segundo": round(event_ns / 1e9, 1),
                "estado": estado or self._estado,
                "tipo": tipo,
                "track_id": track_id,
                "veredicto": None,
            }
        )
        self._siguiente_alerta += 1
        self._avisos += 1
        if tipo == "permanencia":
            self._avisos_permanencia += 1
        else:
            self._avisos_caida += 1
        # Tope de memoria: una prueba larga no debe crecer sin límite.
        if len(self._alertas) > 200:
            del self._alertas[0]

    def _registrar_alertas_sombra(self, shadow_update, event_ns: int) -> None:
        """Registra cada confirmación de caída una sola vez por episodio del track."""
        for track in shadow_update.tracks:
            if track.fall.status.value == "NORMAL":
                self._alerta_caida_activa.discard(track.track_id)
            if (
                track.fall.event is not None
                and track.track_id not in self._alerta_caida_activa
            ):
                self._alerta_caida_activa.add(track.track_id)
                self._registrar_alerta(
                    event_ns, tipo="caida", track_id=track.track_id,
                    estado=track.fall.status.value,
                )

    def _registrar_alertas_permanencia(self, permanencia: dict, event_ns: int) -> list[int]:
        """Registra alertas de permanencia nuevas; devuelve los track_id alertados."""
        alertados: list[int] = []
        for track_id, resultado in permanencia.items():
            if resultado.actualizacion.status.value != "ALERTED":
                self._alerta_permanencia_activa.discard(track_id)
                continue
            if (
                resultado.actualizacion.alert is not None
                and track_id not in self._alerta_permanencia_activa
            ):
                self._alerta_permanencia_activa.add(track_id)
                self._registrar_alerta(
                    event_ns, tipo="permanencia", track_id=track_id,
                    estado=resultado.actualizacion.status.value,
                )
                alertados.append(track_id)
        return alertados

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

    def _leer_siguiente(self) -> int | None:
        """Lee hasta el siguiente fotograma seleccionado (rejilla 8 FPS).

        Los no seleccionados se descartan *al leer*, antes de procesar;
        el seleccionado queda guardado en `self._frame` con su timestamp
        fuente y se procesa exactamente una vez en el siguiente turno:
        que el procesado vaya lento nunca salta una observación elegida.
        Devuelve el timestamp_ns del seleccionado (o `None` en cámara y
        si no se pudo rebobinar tras el final).
        """
        if self._captura is None or self._camara is not None:
            return None
        muestreador = getattr(self, "_muestreador", None)
        if muestreador is None:
            muestreador = _MuestreadorVideo(
                fps_video=getattr(self, "_fps_video", 25.0),
                fps_objetivo=float(getattr(self._args, "fps_objetivo", 15.0) or 15.0),
            )
            self._muestreador = muestreador
        rebobinado = False
        while True:
            pos_msec = _pos_msec_lectura(self._captura)
            leida, frame = self._captura.read()
            if not leida or frame is None:
                if rebobinado:
                    self._frame = None
                    self._error = "el vídeo terminó y no se pudo rebobinar"
                    return None
                # Bucle: se vuelve al primer fotograma del mismo vídeo. Es
                # una vuelta nueva, no la caída anterior: la rejilla de
                # muestreo también empieza de cero.
                rebobinado = True
                self._captura.set(cv2.CAP_PROP_POS_FRAMES, 0)
                muestreador.reiniciar()
                continue
            seleccionado, ts_ns = muestreador.considerar(pos_msec)
            if not seleccionado:
                continue
            if rebobinado and self._procesador is not None:
                self._vueltas += 1
                self._procesador.reiniciar(
                    f"{self._sesion_base}-vuelta-{self._vueltas}"
                )
                motor = getattr(self, "_motor_sombra", None)
                if motor is not None:
                    motor.reset()
                if self._permanencia_multi is not None:
                    self._permanencia_multi.reiniciar()
                self._permanencia_tracks = {}
                self._reiniciar_alertas()
                suavizador = getattr(self, "_suavizador", None)
                if suavizador is not None:
                    suavizador.reiniciar()
                self._diagnostico_sombra = None
                self._estado = "IDLE"
                self._motivo = None
                self._acreditado_s = 0.0
                # La vuelta empieza de cero: no se hereda la espera anterior.
                self._ritmo.reiniciar()
            self._frame = frame
            self._ts_video_ns = ts_ns
            self._instante_s = ts_ns / 1e9
            return ts_ns

    def _frame_jpeg_cacheado(self):
        """Sirve un fotograma cacheado: JPEG temporal + detecciones de caché + motor sombra."""
        if not self._cache_ts or self._cache_frames is None:
            return self._ultimo_jpeg
        if self._cache_pos >= len(self._cache_ts):
            # bucle del evento: nueva vuelta con motor reiniciado
            self._cache_pos = 0
            self._motor_sombra.reset()
            if self._permanencia_multi is not None:
                self._permanencia_multi.reiniciar()
            self._permanencia_tracks = {}
            self._reiniciar_alertas()
            self._suavizador.reiniciar()
            self._diagnostico_sombra = None
            self._fps_proceso = 0.0
            self._ritmo.reiniciar()
        ts = self._cache_ts[self._cache_pos]
        self._cache_pos += 1
        frame_index, detecciones = self._cache_frames[ts]
        evento = self._eventos_cache[self._indice]
        if self._cacheado15:
            imagen = self._leer_frame_cache15(frame_index)
        else:
            nombre_img = self._cache_imagenes.get(ts)
            imagen = cv2.imread(str(evento["carpeta_temporal"] / nombre_img)) if nombre_img else None
        if imagen is None:
            self._error = f"sin imagen temporal para ts={ts} en {evento['event_id']}"
            return self._ultimo_jpeg
        self._frame = imagen
        alto, ancho = imagen.shape[:2]
        self._ancho = ancho; self._alto = alto
        try:
            shadow_update = self._motor_sombra.update(detecciones, event_ns=ts, session_id=self._sesion_base)
            # Coherencia visor/motor: si el filtro estatico esta activo, lo
            # dibujado es lo visible (admitidas sin sospechosos iniciales).
            detecciones_vista = detecciones
            if getattr(self._motor_sombra, "filtro_activo", False):
                detecciones_vista = self._motor_sombra.detecciones_visibles
            # Permanencia por track, independiente del detector de caídas: cada
            # identificador reutiliza su GeometryEvaluator+FloorTimer y solo
            # acredita con sus propias observaciones FLOOR. El resumen visible
            # es el track presente con más tiempo acreditado (o ya alertado);
            # el detalle por persona va en las tarjetas.
            permanencia_todos = (
                self._permanencia_multi.actualizar(
                    shadow_update.tracks, event_ns=ts, session_id=self._sesion_base
                )
                if self._permanencia_multi is not None
                else {}
            )
        except Exception as error:
            self._error = f"error al procesar caché: {error}"
            return self._ultimo_jpeg
        kconf = getattr(self._args, "kconf", 0.5)
        self._frame_id += 1
        self._instante_s = ts / 1e9
        ids_presentes = {track.track_id for track in shadow_update.tracks}
        permanencia = {
            track_id: resultado_perm
            for track_id, resultado_perm in permanencia_todos.items()
            if track_id in ids_presentes
        }
        self._permanencia_tracks = permanencia
        self._origen_resultado = _origen_resultado(
            bool(permanencia), es_cacheado=True
        )
        self._diagnostico_sombra = serializar_diagnostico(
            shadow_update, detecciones_vista,
            confidence_threshold=self._motor_sombra._confidence_threshold,
            event_ns=ts, session_id=self._sesion_base, engine=self._motor_sombra,
            permanencia_por_track=permanencia or None,
        )
        self._diagnostico_sombra["origen_resultado"] = self._origen_resultado
        if permanencia:
            track_rep, resultado_rep = max(
                permanencia.items(),
                key=lambda elemento: (
                    elemento[1].actualizacion.alerted,
                    elemento[1].actualizacion.credited_ns,
                ),
            )
            observacion = resultado_rep.observacion
            actualizacion = resultado_rep.actualizacion
            self._estado = actualizacion.status.value
            self._motivo = observacion.reason or actualizacion.reason
            self._acreditado_s = actualizacion.credited_ns / 1e9
            self._en_suelo = any(
                r.observacion.state is State.FLOOR for r in permanencia.values()
            )
        else:
            from fallmonitor.reglas.permanencia import TimerStatus, TimerUpdate

            observacion = Observation(
                event_ns=ts, session_id=self._sesion_base,
                episode_key="sin-track", state=State.UNKNOWN,
                reason="sin_track_elegible",
            )
            actualizacion = TimerUpdate(
                status=TimerStatus.IDLE, alerted=False, credited_ns=0,
                rearm_credited_ns=0, alert=None, reason="sin_track_elegible",
            )
            self._estado = actualizacion.status.value
            self._motivo = observacion.reason
            self._acreditado_s = 0.0
            self._en_suelo = False
        self._registrar_alertas_sombra(shadow_update, ts)
        self._registrar_alertas_permanencia(permanencia, ts)
        from visor_comun import ResultadoFrame

        resultado = ResultadoFrame(detecciones_vista, observacion, actualizacion)
        self._frames_medidos += 1
        transcurrido = time.perf_counter() - self._inicio_medida
        if transcurrido >= 1.0:
            self._fps_proceso = float(self._frames_medidos / transcurrido)
            self._inicio_medida = time.perf_counter(); self._frames_medidos = 0
        anotado = dibujar_resultado(imagen, resultado, fps=self._fps_proceso, fuente=self.nombre_fuente,
                                    avisos=self._avisos, persistencia_s=getattr(self._args, "persistencia_s", 3.0),
                                    kconf=kconf, suavizador=self._suavizador,
                                    shadow_update=shadow_update,
                                    permanencia_por_track=permanencia or None)
        _dibujar_confianzas(anotado, detecciones_vista, kconf)
        if self._cacheado15 and self._cache15_meta:
            meta = self._cache15_meta
            lineas = [
                f"perfil {meta.get('perfil')} | cache {meta['cache_id'][:8]} "
                f"conf {meta.get('conf_inferencia')} fps_eff {meta.get('fps_efectivo')}",
                f"pesos {(meta.get('weights_sha256') or '')[:12]}",
            ]
            alto_img = anotado.shape[0]
            for i, texto in enumerate(lineas):
                cv2.putText(anotado, texto, (8, alto_img - 34 + i * 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 2,
                            cv2.LINE_AA)
        ok, bufer = cv2.imencode(".jpg", anotado, [int(cv2.IMWRITE_JPEG_QUALITY), getattr(self._args, "jpg_calidad", 90)])
        if ok:
            self._ultimo_jpeg = bufer.tobytes()
        # El siguiente turno se debe al delta real de timestamps de la caché,
        # no a un 1/8 fijo: así 8 FPS son 8 observaciones por segundo real.
        if self._cache_pos < len(self._cache_ts):
            siguiente_ts = self._cache_ts[self._cache_pos]
            self._ritmo.programar((siguiente_ts - ts) / 1e9)
        else:
            self._ritmo.reiniciar()
        self._paso_pendiente = False
        return self._ultimo_jpeg

    def _seleccionar_frame_camara(self, event_ns: int) -> bool:
        """Aplica a la camara la misma rejilla temporal que al video.

        El video selecciona al leer en `_leer_siguiente` y procesa cada
        seleccionado exactamente una vez; la camara web procesaba cada
        fotograma nuevo del lector sin buffer, a la cadencia que marcara
        el coste de procesar. Con la rejilla por sello de captura, a ritmo
        lento no se descarta ningun frame nuevo (cada uno cruza el siguiente
        instante) y a ritmo rapido solo se procesa el primero de cada
        intervalo objetivo, igual que en video.
        """
        return self._seleccionar_frame_camara_ts(event_ns)[0]

    def _seleccionar_frame_camara_ts(self, event_ns: int) -> tuple[bool, int]:
        """Como `_seleccionar_frame_camara` pero devuelve el timestamp muestrado.

        El motor debe recibir la timeline del muestreador, no el
        `event_ns` crudo: al arrancar, varios frames quedan clampados a
        0 y el muestreador ya genera una secuencia creciente ante
        repetidos (respaldo por indice). Pasar el 0 duplicado al tracker
        lo resetea por timestamp no monotónico y fragmenta el tracking;
        en video el frame y su timestamp muestreado viajan juntos.
        """
        muestreador = getattr(self, "_muestreador_camara", None)
        if muestreador is None:
            _lector = getattr(self, "_lector", None)
            _negociado = getattr(_lector, "negociado", None)
            _fps_video = (
                _negociado[0] if _negociado and _negociado[0] > 0 else 25.0
            )
            muestreador = _MuestreadorVideo(
                fps_video=_fps_video,
                fps_objetivo=float(getattr(self._args, "fps_objetivo", 15.0) or 15.0),
            )
            self._muestreador_camara = muestreador
        return muestreador.considerar(event_ns / 1e6)

    def _iniciar_hilo_camara(self) -> None:
        """Arranca el único worker de la fuente de cámara de esta apertura."""
        parar = getattr(self, "_parar_camara", None)
        if parar is None:
            parar = threading.Event()
            self._parar_camara = parar
        parar.clear()
        hilo = threading.Thread(
            target=self._bucle_camara, daemon=True, name="procesador-camara")
        self._hilo_camara = hilo
        hilo.start()

    def _bucle_camara(self) -> None:
        """Procesa cámara en continuo, sin esperar peticiones del stream.

        Cada cliente del MJPEG lee el último JPEG publicado; ni el número
        de clientes ni su ritmo cambian cuántos frames procesa el motor.
        """
        parar = self._parar_camara
        while not parar.is_set():
            antes = getattr(self, "_frame_id", 0)
            try:
                jpeg = self._frame_jpeg_sincrono()
            except Exception as error:  # no tumbar el visor desde el hilo
                self._error = f"error en el hilo de cámara: {error}"
                jpeg = None
            if jpeg is None or getattr(self, "_frame_id", 0) == antes:
                parar.wait(0.005)

    def cerrar(self) -> None:
        """Detiene el worker de cámara y vuelca el registro de métricas."""
        self._cerrar_captura()
        registro = getattr(self, "_registro_metricas", None)
        if registro is not None:
            registro.cerrar()

    def frame_jpeg(self) -> bytes | None:
        """Devuelve el último JPEG publicado en cámara; síncrono en vídeo."""
        hilo = getattr(self, "_hilo_camara", None)
        if (
            getattr(self, "_camara", None) is not None
            and hilo is not None
            and hilo.is_alive()
        ):
            with self._lock:
                return getattr(self, "_ultimo_jpeg", None)
        return self._frame_jpeg_sincrono()

    def _frame_jpeg_sincrono(self) -> bytes | None:
        """Procesa un fotograma y devuelve el JPEG anotado.

        Con cámara devuelve `None` si todavía no ha llegado un fotograma
        nuevo: repetir el mismo solo gastaría GPU y ancho de banda.
        """
        with self._lock:
            if self._eventos_cache:
                if self._pausado and not self._paso_pendiente:
                    return self._ultimo_jpeg
                return self._frame_jpeg_cacheado()
            if self._procesador is None:
                return self._ultimo_jpeg
            if self._pausado and not self._paso_pendiente:
                return self._ultimo_jpeg

            def _event_ns_camara(instante_captura_ns):
                origen_ns = getattr(self, "_inicio_video_ns", None)
                desde_captura = (
                    _evento_ns_camara(instante_captura_ns, origen_ns)
                    if origen_ns is not None
                    else None
                )
                if desde_captura is None:
                    desde_captura = int(
                        (time.perf_counter() - self._inicio_video) * 1e9
                    )
                return desde_captura

            # En un vídeo manda el timestamp fuente del fotograma ya
            # seleccionado al leerlo. En una cámara manda el instante de
            # *captura* que publica el lector, rebasado al origen del
            # vídeo; sin sello, el tiempo real de procesado, porque el
            # temporizador debe medir segundos de verdad.
            instante_captura_ns = None
            event_ns: int | None = None
            camara_ya_seleccionada = False
            if self._camara is not None:
                if self._lector is None:
                    return self._ultimo_jpeg
                if hasattr(self._lector, "siguiente"):
                    # Cola en orden (como en video): se consume descartando
                    # al leer hasta el siguiente seleccionado por rejilla;
                    # ninguno seleccionado se salta aunque el proceso vaya
                    # lento, y cada uno se procesa exactamente una vez.
                    while True:
                        frame, secuencia, instante_captura_ns = (
                            self._lector.siguiente())
                        if frame is None:
                            return None
                        self._secuencia_vista = secuencia
                        self._frame = frame
                        event_ns_crudo = _event_ns_camara(instante_captura_ns)
                        seleccionado, event_ns = self._seleccionar_frame_camara_ts(
                            event_ns_crudo)
                        if seleccionado:
                            camara_ya_seleccionada = True
                            break
                else:
                    frame, secuencia = self._lector.nueva(self._secuencia_vista)
                    if frame is None:
                        return None
                    self._secuencia_vista = secuencia
                    self._frame = frame
                    instante_captura_ns = getattr(
                        self._lector, "instante_ns", None)
                    event_ns = _event_ns_camara(instante_captura_ns)
            elif self._frame is None:
                return self._ultimo_jpeg

            if self._camara is None:
                ts_video = getattr(self, "_ts_video_ns", None)
                event_ns = (
                    int(ts_video)
                    if ts_video is not None
                    else int(self._instante_s * 1e9)
                )
            elif not camara_ya_seleccionada:
                seleccionado, event_ns = self._seleccionar_frame_camara_ts(event_ns)  # type: ignore[arg-type]
                if not seleccionado:
                    return self._ultimo_jpeg
            _t0_proceso = _t1_proceso = None
            permanencia_todos: dict = {}
            _t0_proceso = time.perf_counter()
            try:
                resultado = self._procesador.procesar(
                    self._frame, frame_id=self._frame_id, event_ns=event_ns
                )
                shadow_update = self._motor_sombra.update(
                    resultado.detecciones,
                    event_ns=event_ns,
                    session_id=self._procesador.sesion,
                )
                # Permanencia por track dentro del mismo try: un fallo aquí
                # degrada al último fotograma como el resto del procesado.
                if self._permanencia_multi is not None and shadow_update.tracks:
                    permanencia_todos = self._permanencia_multi.actualizar(
                        shadow_update.tracks,
                        event_ns=event_ns,
                        session_id=self._procesador.sesion,
                    )
            except Exception as error:  # no tumbar el servidor por un frame
                self._error = f"error al procesar: {error}"
                return self._ultimo_jpeg

            _t1_proceso = time.perf_counter()
            self._frame_id += 1
            # En vídeo `_instante_s`/`_ts_video_ns` ya son los del fotograma
            # seleccionado (fijados al leerlo); la cadencia hasta el siguiente
            # se programa al final, tras leerlo, con el delta real entre
            # ambos timestamps. El coste de inferencia se descuenta de esa
            # espera y nunca se suma a ella (`RitmoReproduccion` intacto).
            # Permanencia por track (multi-track), ya calculada en el try:
            # cada identificador tiene su propio evaluador+temporizador,
            # alimentados solo con la geometría de su detección. Sin tracks
            # multi-track se conserva exactamente el camino single-track.
            ids_presentes = {track.track_id for track in shadow_update.tracks}
            permanencia = {
                track_id: resultado_perm
                for track_id, resultado_perm in permanencia_todos.items()
                if track_id in ids_presentes
            }
            self._permanencia_tracks = permanencia
            self._origen_resultado = _origen_resultado(
                bool(permanencia), es_cacheado=False
            )
            self._registrar_alertas_sombra(shadow_update, event_ns)
            detecciones_vista = resultado.detecciones
            if getattr(self._motor_sombra, "filtro_activo", False):
                detecciones_vista = self._motor_sombra.detecciones_visibles
            self._diagnostico_sombra = serializar_diagnostico(
                shadow_update,
                detecciones_vista,
                confidence_threshold=self._motor_sombra._confidence_threshold,
                event_ns=event_ns,
                session_id=self._procesador.sesion,
                engine=self._motor_sombra,
                permanencia_por_track=permanencia or None,
            )
            self._diagnostico_sombra["origen_resultado"] = self._origen_resultado
            if permanencia:
                track_rep, resultado_rep = max(
                    permanencia.items(),
                    key=lambda elemento: (
                        elemento[1].actualizacion.alerted,
                        elemento[1].actualizacion.credited_ns,
                    ),
                )
                self._estado = resultado_rep.actualizacion.status.value
                self._motivo = (
                    resultado_rep.observacion.reason
                    or resultado_rep.actualizacion.reason
                )
                self._acreditado_s = resultado_rep.actualizacion.credited_ns / 1e9
                self._en_suelo = any(
                    r.observacion.state is State.FLOOR for r in permanencia.values()
                )
                for track_id in self._registrar_alertas_permanencia(
                    permanencia, event_ns
                ):
                    unidad = "de reloj" if self._camara is not None else "de vídeo"
                    print(
                        f"  AVISO permanencia ID {track_id} en "
                        f"{self.nombre_fuente} a los {event_ns / 1e9:.2f} s {unidad}",
                        flush=True,
                    )
            else:
                self._estado = resultado.actualizacion.status.value
                self._motivo = resultado.observacion.reason
                self._acreditado_s = resultado.actualizacion.credited_ns / 1e9
                self._en_suelo = resultado.observacion.state is State.FLOOR
                if resultado.actualizacion.alert is not None:
                    self._registrar_alerta(
                        event_ns, tipo="permanencia", track_id=None,
                        estado=resultado.actualizacion.status.value,
                    )
                    unidad = "de reloj" if self._camara is not None else "de vídeo"
                    print(
                        f"  AVISO en {self.nombre_fuente} "
                        f"a los {event_ns / 1e9:.2f} s {unidad}",
                        flush=True,
                    )

            if self._camara is not None:
                self._diagnostico_camara(
                    resultado, event_ns, detecciones=len(resultado.detecciones)
                )

            self._frames_medidos += 1
            transcurrido = time.perf_counter() - self._inicio_medida
            if transcurrido >= 1.0:
                self._fps_proceso = self._frames_medidos / transcurrido
                self._inicio_medida = time.perf_counter()
                self._frames_medidos = 0

            from visor_comun import ResultadoFrame as _RF

            resultado = _RF(detecciones_vista, resultado.observacion, resultado.actualizacion)
            _t2_render = time.perf_counter()
            anotado = dibujar_resultado(
                self._frame,
                resultado,
                fps=self._fps_proceso,
                fuente=self.nombre_fuente,
                avisos=self._avisos,
                persistencia_s=self._args.persistencia_s,
                kconf=self._args.kconf,
                suavizador=self._suavizador,
                shadow_update=shadow_update,
                permanencia_por_track=permanencia or None,
            )
            _dibujar_confianzas(
                anotado, detecciones_vista, self._args.kconf
            )
            _t3_jpeg = time.perf_counter()
            ok, bufer = cv2.imencode(
                ".jpg",
                anotado,
                [int(cv2.IMWRITE_JPEG_QUALITY), self._args.jpg_calidad],
            )
            if ok:
                self._ultimo_jpeg = bufer.tobytes()
            _t4_jpeg = time.perf_counter()

            # Procesar -> dibujar -> codificar ya ocurrió sobre este mismo
            # fotograma; solo ahora se lee el siguiente seleccionado. La
            # cadencia al siguiente es el delta real entre timestamps
            # fuente (como en modo cacheado); si la lectura rebobinó, la
            # vuelta ya reinició el ritmo y no hay delta que programar.
            siguiente_ts = self._leer_siguiente()
            if self._camara is None:
                if siguiente_ts is not None and siguiente_ts > event_ns:
                    self._ritmo.programar((siguiente_ts - event_ns) / 1e9)
                elif siguiente_ts is None and getattr(self, "_ts_video_ns", None) is None:
                    # Sin timestamp fuente (objeto sin pasar por `_abrir`):
                    # se conserva la cadencia previa de 1/fps del vídeo.
                    self._instante_s += 1.0 / self._fps_video
                    self._ritmo.programar(1.0 / self._fps_video)
                else:
                    self._ritmo.reiniciar()
            if self._camara is not None:
                _registro = getattr(self, "_registro_metricas", None)
                if _registro is not None and _registro.activo:
                    _lector = getattr(self, "_lector", None)
                    _delta_prev = (
                        event_ns - self._ultimo_evento_log_ns
                        if getattr(self, "_ultimo_evento_log_ns", None) is not None
                        else None
                    )
                    self._ultimo_evento_log_ns = event_ns
                    _det_top = (
                        max(resultado.detecciones, key=lambda d: d.confidence)
                        if resultado.detecciones else None)
                    _kp = _det_top.keypoints if _det_top else ()

                    def _kpmin(idxs):
                        _vals = [_kp[i].confidence for i in idxs if i < len(_kp)]
                        return round(min(_vals), 3) if _vals else None

                    _registro.registrar({
                        "modo": "camara-web",
                        "event_ns": int(event_ns),
                        "delta_prev_ns": _delta_prev,
                        "instante_captura_ns": instante_captura_ns,
                        "edad_frame_ms": (
                            round(
                                (time.monotonic_ns() - instante_captura_ns) / 1e6,
                                3,
                            )
                            if instante_captura_ns
                            else None
                        ),
                        "secuencia": getattr(self, "_secuencia_vista", None),
                        "descartados": getattr(_lector, "descartados", None),
                        "descartes_por_causa": getattr(
                            _lector, "descartes_por_causa", None),
                        "profundidad_cola": getattr(
                            _lector, "profundidad", None),
                        "detecciones_n": len(resultado.detecciones),
                        "conf_caja_max": (
                            round(_det_top.confidence, 3) if _det_top else None),
                        "kp_hombro_min": _kpmin((5, 6)),
                        "kp_cadera_min": _kpmin((11, 12)),
                        "kp_rodilla_min": _kpmin((13, 14)),
                        "kp_tobillo_min": _kpmin((15, 16)),
                        "track_ids": [
                            t.track_id for t in shadow_update.tracks],
                        "estado": self._estado,
                        "motivo": self._motivo,
                        "acreditado_s": self._acreditado_s,
                        "avisos_caida": self._avisos_caida,
                        "ms_proceso": (
                            round((_t1_proceso - _t0_proceso) * 1000, 3)
                            if _t0_proceso and _t1_proceso
                            else None
                        ),
                        "ms_render": (
                            round((_t3_jpeg - _t2_render) * 1000, 3)
                            if _t2_render and _t3_jpeg
                            else None
                        ),
                        "ms_jpeg": (
                            round((_t4_jpeg - _t3_jpeg) * 1000, 3)
                            if _t3_jpeg and _t4_jpeg
                            else None
                        ),
                    })
            self._paso_pendiente = False
            return self._ultimo_jpeg


def _comprobar_puerto_libre(host: str, puerto: int) -> None:
    """Falla si ya hay otro servidor en el puerto (sin reutilizar dirección).

    Con `allow_reuse_address` (como trae `ThreadingHTTPServer`) dos procesos
    pueden acabar escuchando el mismo puerto en Windows y el navegador
    conectar contra el código de un proceso antiguo. Esta sonda sin
    reutilización detecta la colisión antes de arrancar el servidor real.
    """
    familia = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(familia, socket.SOCK_STREAM) as sonda:
        sonda.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 0)
        sonda.bind((host, puerto))


class _ServidorWeb(ThreadingHTTPServer):
    """Servidor del visor sin reutilización de dirección y con hilos daemon."""

    allow_reuse_address = False
    daemon_threads = True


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
                self._json({"nombres": reproductor.nombres(), "eventos": [{k: str(v) for k, v in e.items() if k not in ("carpeta_temporal","ruta_cache","video_local")} for e in reproductor.eventos()]})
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
                    try:
                        jpeg = reproductor.frame_jpeg()
                    except Exception as error:
                        # Un fallo puntual no debe tumbar el hilo: se avisa
                        # por consola y se reintenta en el siguiente turno.
                        print(f"error en el stream: {error}", flush=True)
                        time.sleep(0.1)
                        continue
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
    """Etiqueta la confianza en el visor web, sin cambiar otros visores.

    Solo se etiquetan los puntos sobre el umbral: los de baja confianza
    (la mayoria en un fantasma) saturaban la imagen de numeros rojos sin
    aportar decision. Fuente y desplazamiento proporcionales al tamaño
    del fotograma y posición recortada dentro de la imagen, para no
    desbordar los bordes ni invadir el panel en vídeos pequeños.
    """
    alto, ancho = imagen.shape[:2]
    escala = max(0.55, min(1.0, min(ancho, alto) / 720))
    tamanyo = 0.4 * escala
    desplazamiento = max(2, round(5 * escala))
    (ancho_texto, _), _ = cv2.getTextSize("0.00", cv2.FONT_HERSHEY_SIMPLEX, tamanyo, 1)
    for detection in detecciones:
        for point in detection.keypoints:
            if point.confidence < umbral:
                continue
            color = (0, 200, 0)
            x = min(max(0, int(point.x) + desplazamiento), max(0, ancho - ancho_texto - 2))
            y = min(max(10, int(point.y) - desplazamiento), max(10, alto - 2))
            cv2.putText(
                imagen,
                f"{point.confidence:.2f}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                tamanyo,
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
    parser.add_argument(
        "--camara-indice",
        type=int,
        default=None,
        metavar="N",
        help=(
            "prueba con una webcam local en vez de con los vídeos "
            "(índice OpenCV, p. ej. 0); excluyente con --camara"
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
    parser.add_argument("--modo", choices=("inferencia", "cacheado", "cacheado15"), default="inferencia", help="cacheado: reproduce predicciones de la caché train sin YOLO/GPU (motor sombra actual); cacheado15: ídem sobre la caché derivada H6 (<=30 FPS, timestamps originales)")
    parser.add_argument("--manifiesto", type=Path, default=DIAGNOSTICO_CSV, help="manifiesto de diagnóstico train (cacheado) y fuente de vídeos por defecto en inferencia: columna video_local")
    parser.add_argument(
        "--perfil",
        choices=sorted(PERFILES),
        default=PERFIL_POR_DEFECTO,
        help=(
            "perfil del motor (allowlist de motor_prueba; por defecto "
            "motor_simple_v1, el motor definitivo)"
        ),
    )
    parser.add_argument(
        "--fps-objetivo",
        type=float,
        default=15.0,
        help=(
            "cadencia de decisión en modo inferencia (muestreo del vídeo); "
            "15 es el régimen habitual de los lanzadores. No aplica a los "
            "modos cacheados (manda la cadencia de la caché)"
        ),
    )
    agregar_argumentos_comunes(parser, incluir_sin_ventana=False)
    for accion in parser._actions:
        if accion.dest == "pesos":
            accion.required = False
    args = parser.parse_args(argv)
    if not (args.fps_objetivo > 0):
        print("error: --fps-objetivo debe ser positivo", file=sys.stderr)
        return 2
    if args.camara and args.camara_indice is not None:
        print("error: --camara y --camara-indice son excluyentes", file=sys.stderr)
        return 2
    fuente_camara = _fuente_camara(args)
    if args.modo == "inferencia":
        if args.pesos is None or not args.pesos.is_file():
            print(f"error: no existe el peso {args.pesos}", file=sys.stderr)
            return 2

    if fuente_camara is not None:
        # Con cámara no hay lista ni navegación: una única fuente en directo.
        # El nombre es solo para la página; la captura usa la fuente.
        rutas = [Path("camara-local" if isinstance(fuente_camara, int) else "camara-ip")]
    else:
        rutas = list(args.rutas)
        if args.carpeta is not None:
            rutas.extend(sorted(args.carpeta.glob("*.mp4")))
        if not rutas and args.modo == "inferencia":
            # Por defecto, los 40 vídeos seleccionados del manifiesto
            # (video_local, relativos a la raíz). Con rutas posicionales o
            # --carpeta se respeta lo pedido; sin manifiesto utilizable se
            # vuelve al glob histórico de assets/videos/*.mp4.
            try:
                rutas = cargar_videos_del_manifiesto(args.manifiesto)
            except Exception:
                rutas = []
            if rutas:
                print(f"  vídeos del manifiesto: {len(rutas)} ({args.manifiesto})", flush=True)
        if not rutas:
            rutas = sorted(DIRECTORIO_VIDEOS.glob("*.mp4"))
        rutas = [ruta for ruta in rutas if ruta.is_file()]
        if not rutas:
            print("error: no hay vídeos que reproducir", file=sys.stderr)
            return 2

    if args.modo not in ("cacheado", "cacheado15"):
        args.dispositivo = _dispositivo_con_margen(args.dispositivo)

    eventos_cache = None
    adaptador = None
    if args.modo == "cacheado15":
        if not CACHE15_ROOT.is_dir():
            print("error: la caché f2d423dc no está en este árbol (no se entrega; son ~202 MB locales)", file=sys.stderr)
            return 2
        try:
            eventos_cache = cargar_eventos_cache15()
        except Exception as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"  modo cacheado15: {len(eventos_cache)} eventos desde cache "
              f"{CACHE15_ID[:8]} (sin YOLO, CPU)", flush=True)
        rutas = [Path(e["event_id"]) for e in eventos_cache]
    elif args.modo == "cacheado":
        try:
            eventos_cache = cargar_eventos_cache(args.manifiesto)
        except Exception as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        print(f"  modo cacheado: {len(eventos_cache)} eventos train desde {args.manifiesto} (sin YOLO, CPU)", flush=True)
        rutas = [Path(e["event_id"]) for e in eventos_cache]
    else:
        from fallmonitor.pose import PoseAdapter
        try:
            adaptador = PoseAdapter.from_weights(args.pesos)
        except Exception as error:
            print(f"error al cargar los pesos: {error}", file=sys.stderr)
            return 2
        print(f"  pesos: {args.pesos}  (dispositivo: {args.dispositivo})", flush=True)
        if fuente_camara is not None:
            if isinstance(fuente_camara, int):
                print(f"  fuente: webcam local (índice {fuente_camara})", flush=True)
            else:
                print(f"  fuente: cámara {urlparse(fuente_camara).netloc}", flush=True)

    try:
        reproductor = Reproductor(rutas, adaptador, args, camara=fuente_camara if args.modo not in ("cacheado", "cacheado15") else None, eventos_cache=eventos_cache, cacheado15=(args.modo == "cacheado15"))
    except (RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        _comprobar_puerto_libre(args.host, args.puerto)
        servidor = _ServidorWeb(
            (args.host, args.puerto), _crear_handler(reproductor)
        )
    except OSError as error:
        print(
            f"error: no se puede escuchar en {args.host}:{args.puerto} "
            f"({error}); ¿hay ya otro visor abierto en ese puerto?",
            file=sys.stderr,
        )
        return 2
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
                    "Revisa fallmonitor/lanzadores/config_red.txt."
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
        reproductor.cerrar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
