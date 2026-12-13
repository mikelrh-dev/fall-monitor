"""S37/F0/F1: adaptador runtime opt-in y fuentes simuladas.

Ejercita el runtime real (``ShadowRuleEngine`` multi-track + ``PermanenciaMultiTrack``
por track, tal como los cablean los visores) sobre detecciones sintéticas
deterministas, sin cámara, pesos ni caché. No cablea producción ni los visores:
es una pieza experimental y desechable de ``experiments/s37``.

Capacidad implementada, no objetivo final: los escenarios comprueban contratos
del runtime (cotas de contextos vivos, reinicios por sesión o por timestamp no
monotónico, acreditación de permanencia sin abonar huecos y abstención opt-in
de zonas S31). No miden eficacia de campo ni sustituyen a la evaluación con
datos reales.

Las cuentas de contextos internos (``ShadowRuleEngine._track_contexts`` y
``PermanenciaMultiTrack._contextos``) se leen con ``getattr`` de solo lectura,
sin mutar nada: son la evidencia observable de la cota de memoria.

Ejecutar desde la raíz del repositorio (solo CPU):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    $env:CUDA_VISIBLE_DEVICES=''
    .\\.venv\\Scripts\\python.exe -B experiments/s37/adaptador_runtime_s37.py

Salida única de escritura: ``experiments/s37/salidas/escenarios_s37.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

RAIZ = Path(__file__).resolve().parents[2]
for _ruta in (RAIZ / "src", RAIZ / "scripts"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))

from entrega_v2.contracts import Detection, Keypoint  # noqa: E402
from entrega_v2.reglas.configuracion import (  # noqa: E402
    ShadowRuleSettings,
    load_shadow_rule_settings,
)
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from entrega_v2.reglas.permanencia_multi import PermanenciaMultiTrack  # noqa: E402
from entrega_v2.reglas.postura import GeometryCriteria, GeometryEvaluator  # noqa: E402
from entrega_v2.reglas.zonas_superficie import (  # noqa: E402
    EvaluadorConZonas,
    ZonasSuperficieConfig,
    cargar_zonas_superficie,
)

# -- constantes del banco sintético -----------------------------------------

FPS_SINTETICO = 8.0
PASO_NS = 125_000_000  # 8 FPS
EPOCH_NS = 1_700_000_000_000_000_000  # época sintética fija (no es wall clock real)

CONFIG_C2 = RAIZ / "configs" / "visor_prueba.json"
CONFIG_C8 = RAIZ / "configs" / "candidata_s27_c8_experimental.json"
CONFIG_C8GAP = RAIZ / "configs" / "candidata_s28_c8gap_experimental.json"
CONFIG_CANDIDATA_S29 = (
    RAIZ / "configs" / "candidata_s29_c8gap_trunk20_experimental.json"
)
CONFIG_SHIFT20 = RAIZ / "configs" / "candidata_s29_shift20_experimental.json"
RUTA_ZONAS_FICTICIAS = (
    RAIZ / "experiments" / "permanencia" / "ejemplo_zonas_FICTICIO.json"
)
SALIDA_ESCENARIOS = RAIZ / "experiments" / "s37" / "salidas" / "escenarios_s37.json"

# Misma allowlist por nombre que scripts/motor_prueba.py (S51), más el nombre
# previo ``candidata_s29`` que se conserva por compatibilidad. C2 es el
# default; ninguna candidata está promocionada.
PERFILES: Mapping[str, Path] = {
    "c2": CONFIG_C2,
    "c8": CONFIG_C8,
    "c8gap": CONFIG_C8GAP,
    "shift20": CONFIG_SHIFT20,
    "trunk20": CONFIG_CANDIDATA_S29,
    "candidata_s29": CONFIG_CANDIDATA_S29,
}
PERFIL_POR_DEFECTO = "c2"

# Parámetros de permanencia de los visores (scripts/visor_comun.py::agregar_argumentos_comunes):
# 3 s de persistencia, 2 s de rearme, 0,5 s de hueco máximo y tolerancia de huecos apagada.
PERSISTENCIA_S = 3.0
REARME_S = 2.0
MAX_GAP_S = 0.5

# Criterios geométricos por defecto de los visores (kconf 0,5; aspecto 1,1;
# tronco 60°; extensión 160°; IoU de asociación 0,3).
CRITERIOS_VISOR = GeometryCriteria(
    min_trunk_keypoint_conf=0.5,
    min_leg_keypoint_conf=0.5,
    box_aspect_min=1.1,
    trunk_angle_max_deg=60.0,
    min_leg_extension_deg=160.0,
    min_association_iou=0.3,
)

SESION_S37 = "sesion-s37"

# Cotas declaradas a partir de la auditoría F0 para el escenario C (una
# aparición de 0,5 s por segundo durante 200 s):
# - motor: max_gap del tracker 0,75 s y espaciado 1 s -> como mucho 2 tracks vivos;
# - permanencia: horizonte max(2*0,5, 3,0) = 3,0 s y espaciado 1 s -> como mucho 4;
# - total simultáneo 6; tras 4 s de silencio final no queda ninguno (cota final 2).
COTA_MOTOR_SESION_LARGA = 2
COTA_PERMANENCIA_SESION_LARGA = 4
COTA_TOTAL_SESION_LARGA = 6
COTA_CONTEXTOS_FINALES = 2


# -- runtime opt-in --------------------------------------------------------


@dataclass
class RuntimeS37:
    """Motor sombra + permanencia multi-track de un perfil, con zonas opt-in."""

    perfil: str
    motor: ShadowRuleEngine
    permanencia: PermanenciaMultiTrack
    ajustes: ShadowRuleSettings
    zonas: ZonasSuperficieConfig | None = None


def _fabrica_con_zonas(zonas: ZonasSuperficieConfig):
    """Fábrica de evaluadores que envuelve la geometría base con zonas S31."""

    def fabrica(criterios: GeometryCriteria):
        return EvaluadorConZonas(GeometryEvaluator(criterios), zonas)

    return fabrica


def construir_runtime(
    perfil: str = PERFIL_POR_DEFECTO,
    zonas: ZonasSuperficieConfig | None = None,
) -> RuntimeS37:
    """Construye el runtime experimental de un perfil.

    ``perfil`` es un nombre de la allowlist (C2 por defecto); un nombre
    desconocido lanza ``ValueError`` sin fallback. Las zonas S31 están
    apagadas por defecto: solo si se pasan explícitamente se envuelve el
    evaluador geométrico de la permanencia con ``EvaluadorConZonas``.
    """
    try:
        ruta = PERFILES[perfil]
    except KeyError as error:
        raise ValueError(
            f"perfil desconocido: {perfil!r}; válidos: {sorted(PERFILES)}"
        ) from error
    if zonas is not None and not isinstance(zonas, ZonasSuperficieConfig):
        raise ValueError("zonas debe ser ZonasSuperficieConfig o None")

    ajustes = load_shadow_rule_settings(ruta)
    motor = ShadowRuleEngine(settings=ajustes)
    fabrica = GeometryEvaluator if zonas is None else _fabrica_con_zonas(zonas)
    permanencia = PermanenciaMultiTrack(
        CRITERIOS_VISOR,
        persistence_s=PERSISTENCIA_S,
        rearm_s=REARME_S,
        max_gap_s=MAX_GAP_S,
        fabrica_evaluador=fabrica,
    )
    return RuntimeS37(
        perfil=perfil,
        motor=motor,
        permanencia=permanencia,
        ajustes=ajustes,
        zonas=zonas,
    )


# -- fuente sintética ------------------------------------------------------


@dataclass(frozen=True)
class FotogramaSintetico:
    """Un fotograma simulado: marca temporal causal, sesión y detecciones."""

    event_ns: int
    session_id: str
    detecciones: tuple[Detection, ...]


def _deteccion(
    bbox: tuple[float, float, float, float],
    posiciones: Mapping[int, tuple[float, float]],
    *,
    confianza: float = 0.9,
) -> Detection:
    """Detección de 17 puntos; los índices no indicados caen en el centro de la caja.

    Mismo patrón que ``tests/test_zonas_superficie_s31.py::_deteccion``.
    """
    x1, y1, x2, y2 = bbox
    centro = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    puntos = []
    for indice in range(17):
        x, y = posiciones.get(indice, centro)
        puntos.append(Keypoint(x=float(x), y=float(y), confidence=confianza))
    return Detection(
        bbox=tuple(float(valor) for valor in bbox),
        confidence=0.9,
        keypoints=tuple(puntos),
    )


def persona_de_pie(
    desplazamiento_x: float = 0.0, desplazamiento_y: float = 0.0
) -> Detection:
    """Persona erguida: caja vertical, tronco casi vertical y pierna extendida.

    Geometría: ``CLEAR_UPRIGHT`` (permanencia sin crédito) y postura ``STANDING``.
    Patrón de ``tests/test_zonas_superficie_s31.py::_de_pie``.
    """
    dx, dy = float(desplazamiento_x), float(desplazamiento_y)
    return _deteccion(
        (300 + dx, 100 + dy, 420 + dx, 400 + dy),
        {
            5: (345 + dx, 150 + dy),
            6: (375 + dx, 150 + dy),
            11: (350 + dx, 300 + dy),
            12: (370 + dx, 300 + dy),
            13: (350 + dx, 350 + dy),
            14: (370 + dx, 350 + dy),
            15: (350 + dx, 400 + dy),
            16: (370 + dx, 400 + dy),
        },
    )


def persona_tumbada_suelo(
    desplazamiento_x: float = 0.0, desplazamiento_y: float = 0.0
) -> Detection:
    """Persona tumbada con contacto en la zona de suelo.

    Caja ancha y baja, tronco ~68° y tobillos bajos: ``FLOOR`` geométrico y
    postura ``LYING``. Patrón de
    ``tests/test_zonas_superficie_s31.py::_tumbado_en_suelo``.
    """
    dx, dy = float(desplazamiento_x), float(desplazamiento_y)
    return _deteccion(
        (400 + dx, 480 + dy, 900 + dx, 650 + dy),
        {
            5: (430 + dx, 500 + dy),
            6: (470 + dx, 500 + dy),
            11: (480 + dx, 520 + dy),
            12: (520 + dx, 520 + dy),
            15: (500 + dx, 640 + dy),
            16: (800 + dx, 640 + dy),
        },
    )


def persona_tumbada_cama(
    desplazamiento_x: float = 0.0, desplazamiento_y: float = 0.0
) -> Detection:
    """Misma postura horizontal, pero con caja y tobillos en la zona de cama.

    Patrón de ``tests/test_zonas_superficie_s31.py::_tumbada_en_cama``.
    """
    dx, dy = float(desplazamiento_x), float(desplazamiento_y)
    return _deteccion(
        (100 + dx, 130 + dy, 500 + dx, 350 + dy),
        {
            5: (130 + dx, 160 + dy),
            6: (170 + dx, 160 + dy),
            11: (180 + dx, 180 + dy),
            12: (220 + dx, 180 + dy),
            15: (200 + dx, 340 + dy),
            16: (400 + dx, 340 + dy),
        },
    )


def interpolar_deteccion(
    desde: Detection, hasta: Detection, fraccion: float
) -> Detection:
    """Interpola caja y puntos entre dos detecciones (transición gradual).

    Evita el salto brusco de caja que rompería la asociación del tracker.
    Patrón de ``tests/test_permanencia_multi.py::_interpolar``.
    """
    if not 0.0 <= fraccion <= 1.0:
        raise ValueError("fraccion debe estar en [0, 1]")
    bbox = tuple(
        a + (b - a) * fraccion for a, b in zip(desde.bbox, hasta.bbox)
    )
    puntos = tuple(
        Keypoint(
            x=a.x + (b.x - a.x) * fraccion,
            y=a.y + (b.y - a.y) * fraccion,
            confidence=min(a.confidence, b.confidence),
        )
        for a, b in zip(desde.keypoints, hasta.keypoints)
    )
    return Detection(bbox=bbox, confidence=0.9, keypoints=puntos)


def _fotograma(
    indice: int,
    detecciones: Sequence[Detection],
    *,
    session_id: str = SESION_S37,
    inicio_ns: int = EPOCH_NS,
) -> FotogramaSintetico:
    """Fotograma en la cadencia sintética: ``inicio_ns + indice * 125 ms``."""
    return FotogramaSintetico(
        event_ns=inicio_ns + indice * PASO_NS,
        session_id=session_id,
        detecciones=tuple(detecciones),
    )


def cargar_zonas_ficticias() -> ZonasSuperficieConfig:
    """Zonas ficticias de ejemplo de S31 (no describen ninguna cámara real)."""
    return cargar_zonas_superficie(RUTA_ZONAS_FICTICIAS)


# -- escenarios ------------------------------------------------------------


def escenario_multi_persona() -> list[FotogramaSintetico]:
    """S-A: 2 personas de pie y 1 que cae desde la posición central y queda tumbada.

    12 s (96 fotogramas): 1 s de pie, transición de 3 fotogramas y 10,6 s tumbada.
    """
    de_pie_izquierda = persona_de_pie(desplazamiento_x=-200.0)
    de_pie_derecha = persona_de_pie(desplazamiento_x=800.0)
    origen = persona_de_pie()
    destino = persona_tumbada_suelo()
    fotogramas = []
    for indice in range(96):
        if indice < 8:
            detecciones = (de_pie_izquierda, de_pie_derecha, origen)
        elif indice < 11:
            fraccion = (indice - 7) / 3.0
            detecciones = (
                de_pie_izquierda,
                de_pie_derecha,
                interpolar_deteccion(origen, destino, fraccion),
            )
        else:
            detecciones = (de_pie_izquierda, de_pie_derecha, destino)
        fotogramas.append(_fotograma(indice, detecciones))
    return fotogramas


def escenario_desconexion() -> list[FotogramaSintetico]:
    """S-B: presencia 2 s, ausencia 3 s sin detecciones y vuelta tumbada 4 s.

    72 fotogramas: 0-15 presencia (de pie y caída), 16-39 ausencia, 40-71 vuelta.
    """
    origen = persona_de_pie()
    destino = persona_tumbada_suelo()
    fotogramas = []
    for indice in range(72):
        if indice < 4:
            detecciones: tuple[Detection, ...] = (origen,)
        elif indice < 7:
            detecciones = (
                interpolar_deteccion(origen, destino, (indice - 3) / 3.0),
            )
        elif indice < 16:
            detecciones = (destino,)
        elif indice < 40:
            detecciones = ()
        else:
            detecciones = (destino,)
        fotogramas.append(_fotograma(indice, detecciones))
    return fotogramas


def escenario_sesion_larga(n_apariciones: int = 200) -> list[FotogramaSintetico]:
    """S-C: apariciones cortas y encadenadas (0,5 s presentes + 0,5 s ausentes).

    Cada aparición usa una posición distinta para forzar un track nuevo; al
    final se añaden 4 s de silencio para que expiren todos los contextos.
    """
    if n_apariciones < 1:
        raise ValueError("n_apariciones debe ser positivo")
    fotogramas = []
    indice = 0
    for aparicion in range(n_apariciones):
        deteccion = persona_de_pie(desplazamiento_x=120.0 * (aparicion % 8))
        for _ in range(4):
            fotogramas.append(_fotograma(indice, (deteccion,)))
            indice += 1
        for _ in range(4):
            fotogramas.append(_fotograma(indice, ()))
            indice += 1
    for _ in range(32):  # 4 s de silencio final
        fotogramas.append(_fotograma(indice, ()))
        indice += 1
    return fotogramas


def escenario_cambio_sesion() -> list[FotogramaSintetico]:
    """S-D: la misma persona cae y queda tumbada; la sesión cambia en el fotograma 16."""
    origen = persona_de_pie()
    destino = persona_tumbada_suelo()
    fotogramas = []
    for indice in range(32):
        session_id = "sesion-s37-1" if indice < 16 else "sesion-s37-2"
        if indice < 8:
            detecciones: tuple[Detection, ...] = (origen,)
        elif indice < 11:
            detecciones = (
                interpolar_deteccion(origen, destino, (indice - 7) / 3.0),
            )
        else:
            detecciones = (destino,)
        fotogramas.append(
            _fotograma(indice, detecciones, session_id=session_id)
        )
    return fotogramas


def escenario_timestamp_no_monotonico() -> list[FotogramaSintetico]:
    """S-E: un fotograma retrocede 50 ms respecto al anterior (índice 10)."""
    deteccion = persona_tumbada_suelo()
    fotogramas = []
    for indice in range(20):
        if indice == 10:
            event_ns = EPOCH_NS + 9 * PASO_NS - 50_000_000
        else:
            event_ns = EPOCH_NS + indice * PASO_NS
        fotogramas.append(
            FotogramaSintetico(
                event_ns=event_ns,
                session_id=SESION_S37,
                detecciones=(deteccion,),
            )
        )
    return fotogramas


def escenario_zonas() -> list[FotogramaSintetico]:
    """S-F: dos personas tumbadas, una con contacto en suelo y otra en cama."""
    fotogramas = []
    for indice in range(8):
        fotogramas.append(
            _fotograma(
                indice, (persona_tumbada_suelo(), persona_tumbada_cama())
            )
        )
    return fotogramas


# -- ejecución y recogida de métricas -------------------------------------


@dataclass(frozen=True)
class ResultadoFotogramaS37:
    """Lo observable de un fotograma tras motor + permanencia (sin mutar nada)."""

    indice: int
    event_ns: int
    session_id: str
    n_tracks_motor: int
    n_contextos_motor: int
    n_contextos_permanencia: int
    n_candidatos_ausentes: int
    alertas_motor: tuple[tuple[int, int], ...]
    alertas_permanencia: tuple[tuple[int, int], ...]
    acreditado_ns: dict[int, int]
    estados_motor: dict[int, str]
    estados_permanencia: dict[int, str]
    hits_motor: dict[int, int]
    ids_motor: tuple[int, ...]


def procesar_escenario(
    runtime: RuntimeS37, fotogramas: Sequence[FotogramaSintetico]
) -> list[ResultadoFotogramaS37]:
    """Alimenta motor + permanencia por fotograma, como hacen los visores.

    El orden replica ``scripts/probar_web.py``: primero
    ``motor.update(detecciones)`` y después
    ``permanencia.actualizar(motor_update.tracks)`` con la misma marca temporal
    y sesión. Los conteos internos se leen con ``getattr`` de solo lectura; este
    adaptador nunca escribe en el estado privado de motor ni permanencia.
    """
    resultados = []
    for indice, fotograma in enumerate(fotogramas):
        actualizacion = runtime.motor.update(
            fotograma.detecciones,
            event_ns=fotograma.event_ns,
            session_id=fotograma.session_id,
        )
        permanencia = runtime.permanencia.actualizar(
            actualizacion.tracks,
            event_ns=fotograma.event_ns,
            session_id=fotograma.session_id,
        )
        alertas_motor = tuple(
            (track.track_id, track.fall.event.event_ns)
            for track in actualizacion.tracks
            if track.fall.event is not None
        )
        alertas_permanencia = tuple(
            (track_id, resultado.actualizacion.alert.event_ns)
            for track_id, resultado in permanencia.items()
            if resultado.actualizacion.alert is not None
        )
        resultados.append(
            ResultadoFotogramaS37(
                indice=indice,
                event_ns=fotograma.event_ns,
                session_id=fotograma.session_id,
                n_tracks_motor=len(actualizacion.tracks),
                # Lectura privada de solo lectura (evidencia de cota):
                n_contextos_motor=len(getattr(runtime.motor, "_track_contexts", {})),
                n_contextos_permanencia=len(
                    getattr(runtime.permanencia, "_contextos", {})
                ),
                n_candidatos_ausentes=len(actualizacion.absent_candidates),
                alertas_motor=alertas_motor,
                alertas_permanencia=alertas_permanencia,
                acreditado_ns={
                    track_id: resultado.actualizacion.credited_ns
                    for track_id, resultado in permanencia.items()
                },
                estados_motor={
                    track.track_id: track.fall.status.value
                    for track in actualizacion.tracks
                },
                estados_permanencia={
                    track_id: resultado.observacion.state.value
                    for track_id, resultado in permanencia.items()
                },
                hits_motor={
                    track.track_id: track.hits for track in actualizacion.tracks
                },
                ids_motor=tuple(track.track_id for track in actualizacion.tracks),
            )
        )
    return resultados


def _observado(resultados: Sequence[ResultadoFotogramaS37]) -> dict[str, Any]:
    """Resumen contable de un escenario para el payload (recomputable)."""
    ultimo = resultados[-1]
    ids = sorted(
        {track_id for resultado in resultados for track_id in resultado.acreditado_ns}
    )
    return {
        "fotogramas": len(resultados),
        "duracion_simulada_s": len(resultados) * PASO_NS / 1e9,
        "max_contextos_motor": max(r.n_contextos_motor for r in resultados),
        "max_contextos_permanencia": max(
            r.n_contextos_permanencia for r in resultados
        ),
        "max_contextos_total": max(
            r.n_contextos_motor + r.n_contextos_permanencia for r in resultados
        ),
        "contextos_finales": {
            "motor": ultimo.n_contextos_motor,
            "permanencia": ultimo.n_contextos_permanencia,
        },
        "alertas_motor": [
            [track_id, event_ns]
            for resultado in resultados
            for track_id, event_ns in resultado.alertas_motor
        ],
        "alertas_permanencia": [
            [track_id, event_ns]
            for resultado in resultados
            for track_id, event_ns in resultado.alertas_permanencia
        ],
        "acreditado_final_ns": {
            str(track_id): valor
            for track_id, valor in ultimo.acreditado_ns.items()
        },
        "acreditado_max_ns": {
            str(track_id): max(
                resultado.acreditado_ns.get(track_id, 0) for resultado in resultados
            )
            for track_id in ids
        },
    }


# -- auditoría F0 (contratos y cotas con evidencia path:línea) --------------

AUDITORIA: tuple[dict[str, Any], ...] = (
    {
        "componente": "motor_sombra (ShadowRuleEngine)",
        "contrato": (
            "Un _TrackContext (estabilizador + detector) por track id; se crea "
            "al observar y se borra en la misma pasada cuando el id deja de estar "
            "activo en el multi-tracker; reset() vacía el diccionario."
        ),
        "cota": (
            "nº de tracks vivos del multi-tracker (el borrado ocurre en la "
            "pasada siguiente a la expiración del track)"
        ),
        "evidencia": [
            "src/entrega_v2/reglas/motor_sombra.py:127",
            "src/entrega_v2/reglas/motor_sombra.py:172",
            "src/entrega_v2/reglas/motor_sombra.py:190",
            "src/entrega_v2/reglas/motor_sombra.py:129",
        ],
    },
    {
        "componente": "MultiPersonTracker",
        "contrato": (
            "Los tracks caducan a max_gap_ns desde su última observación y se "
            "borran en _expire; reset() (cambio de sesión o timestamp no "
            "monotónico) vacía tracks y reinicia identificadores."
        ),
        "cota": "nº de personas presentes en la ventana de max_gap (750 ms en visor_prueba.json)",
        "evidencia": [
            "src/entrega_v2/reglas/seguimiento_postura.py:447",
            "src/entrega_v2/reglas/seguimiento_postura.py:351",
            "src/entrega_v2/reglas/seguimiento_postura.py:322",
            "configs/visor_prueba.json:14",
        ],
    },
    {
        "componente": "FallDetector (por track)",
        "contrato": (
            "Deque de muestras acotado por _max_motion_window_ns (se descartan "
            "las muestras anteriores a la ventana); reset en sesión nueva o "
            "timestamp no monotónico; el latch se limpia con reset."
        ),
        "cota": "≈ max_motion_window / periodo de fotograma + 1 (1,2 s a 8 FPS ≈ 10 muestras)",
        "evidencia": [
            "src/entrega_v2/reglas/evento_caida.py:279",
            "src/entrega_v2/reglas/evento_caida.py:718",
            "src/entrega_v2/reglas/evento_caida.py:352",
            "src/entrega_v2/reglas/evento_caida.py:365",
            "src/entrega_v2/reglas/evento_caida.py:376",
            "src/entrega_v2/reglas/configuracion.py:179",
        ],
    },
    {
        "componente": "PostureStabilizer (por track)",
        "contrato": (
            "Solo escalares (candidato, marcas); descarta candidato y postura "
            "estable en cambio de sesión o timestamp no monotónico."
        ),
        "cota": "O(1) por track",
        "evidencia": [
            "src/entrega_v2/reglas/seguimiento_postura.py:505",
            "src/entrega_v2/reglas/seguimiento_postura.py:483",
        ],
    },
    {
        "componente": "PermanenciaMultiTrack",
        "contrato": (
            "Un contexto (evaluador + temporizador) por track id; se borra "
            "cuando event_ns - ultima_vez_ns > conservar_ausencia, o todo con "
            "reiniciar() en un cambio de vuelta."
        ),
        "cota": (
            "apariciones en los últimos max(2*max_gap, persistencia) = 3,0 s "
            "con los parámetros de visor"
        ),
        "evidencia": [
            "src/entrega_v2/reglas/permanencia_multi.py:85",
            "src/entrega_v2/reglas/permanencia_multi.py:81",
            "src/entrega_v2/reglas/permanencia_multi.py:158",
            "src/entrega_v2/reglas/permanencia_multi.py:87",
        ],
    },
    {
        "componente": "FloorTimer",
        "contrato": (
            "Reset completo en cambio de sesión; ignora marcas repetidas o "
            "anteriores; reinicia la acumulación si el hueco supera max_gap; "
            "solo acredita intervalos entre observaciones FLOOR consecutivas."
        ),
        "cota": "O(1) por track; la acumulación nunca excede lo observado en suelo",
        "evidencia": [
            "src/entrega_v2/reglas/permanencia.py:125",
            "src/entrega_v2/reglas/permanencia.py:132",
            "src/entrega_v2/reglas/permanencia.py:172",
            "src/entrega_v2/reglas/permanencia.py:243",
        ],
    },
)

RESUMEN_AUDITORIA = (
    "Sin crecimiento no acotado en los escenarios A-F: los contextos del motor "
    "se borran al expirar el track (750 ms) y los de permanencia a los 3 s de "
    "ausencia; las estructuras internas restantes son escalares o deques "
    "acotados por ventana. Ningún escenario demuestra fuga de contexto."
)


# -- payload ---------------------------------------------------------------


def _incrementos_positivos(
    resultados: Sequence[ResultadoFotogramaS37], desde: int, hasta: int
) -> int:
    """Suma de incrementos positivos de acreditado en [desde, hasta]."""
    total = 0
    for indice in range(desde, hasta + 1):
        actual = resultados[indice].acreditado_ns
        anterior = resultados[indice - 1].acreditado_ns
        for track_id, valor in actual.items():
            total += max(0, valor - anterior.get(track_id, 0))
    return total


def ejecutar_escenarios() -> dict[str, Any]:
    """Ejecuta A-F y devuelve el payload con auditoría y métricas observadas."""
    escenarios: dict[str, dict[str, Any]] = {}

    resultados_a = procesar_escenario(construir_runtime(), escenario_multi_persona())
    escenarios["A_multi_persona"] = {
        "descripcion": "2 de pie + 1 que cae y queda tumbada 12 s; contextos == 3.",
        "perfil": "c2",
        "observado": _observado(resultados_a),
    }

    resultados_b = procesar_escenario(construir_runtime(), escenario_desconexion())
    observado_b = _observado(resultados_b)
    observado_b["hueco"] = {
        "fotogramas": 24,
        "suma_incrementos_positivos_ns": _incrementos_positivos(
            resultados_b, 16, 39
        ),
        "contextos_motor_al_final_del_hueco": resultados_b[39].n_contextos_motor,
        "contextos_permanencia_al_final_del_hueco": resultados_b[39].n_contextos_permanencia,
    }
    escenarios["B_desconexion"] = {
        "descripcion": "Presencia 2 s, ausencia 3 s y vuelta tumbada 4 s.",
        "perfil": "c2",
        "observado": observado_b,
    }

    resultados_c = procesar_escenario(construir_runtime(), escenario_sesion_larga())
    observado_c = _observado(resultados_c)
    observado_c["cotas_declaradas"] = {
        "motor": COTA_MOTOR_SESION_LARGA,
        "permanencia": COTA_PERMANENCIA_SESION_LARGA,
        "total": COTA_TOTAL_SESION_LARGA,
        "final": COTA_CONTEXTOS_FINALES,
    }
    observado_c["tracks_distintos"] = len(
        {track_id for resultado in resultados_c for track_id in resultado.ids_motor}
    )
    escenarios["C_sesion_larga"] = {
        "descripcion": (
            "200 apariciones de 0,5 s, una por segundo, durante 200 s "
            "simulados, más 4 s de silencio final."
        ),
        "perfil": "c2",
        "observado": observado_c,
    }

    resultados_d = procesar_escenario(construir_runtime(), escenario_cambio_sesion())
    observado_d = _observado(resultados_d)
    observado_d["cambio"] = {
        "fotograma": 16,
        "hits_antes": resultados_d[15].hits_motor,
        "hits_en_el_cambio": resultados_d[16].hits_motor,
        "acreditado_antes_ns": resultados_d[15].acreditado_ns,
        "acreditado_en_el_cambio_ns": resultados_d[16].acreditado_ns,
        "max_acreditado_posterior_ns": max(
            resultado.acreditado_ns.get(1, 0) for resultado in resultados_d[17:]
        ),
        "alertas_motor_antes": sum(
            len(resultado.alertas_motor) for resultado in resultados_d[:16]
        ),
        "alertas_motor_despues": sum(
            len(resultado.alertas_motor) for resultado in resultados_d[16:]
        ),
    }
    escenarios["D_cambio_sesion"] = {
        "descripcion": "Misma persona tumbada con session_id distinto en el fotograma 16.",
        "perfil": "c2",
        "observado": observado_d,
    }

    resultados_e = procesar_escenario(
        construir_runtime(), escenario_timestamp_no_monotonico()
    )
    observado_e = _observado(resultados_e)
    observado_e["timestamp_malo"] = {
        "fotograma": 10,
        "event_ns_anterior": resultados_e[9].event_ns,
        "event_ns_malo": resultados_e[10].event_ns,
        "contextos_motor_en_el_fotograma_malo": resultados_e[10].n_contextos_motor,
        "acreditado_antes_ns": resultados_e[9].acreditado_ns,
        "acreditado_en_el_fotograma_malo_ns": resultados_e[10].acreditado_ns,
        "incremento_al_retomar_ns": {
            str(track_id): resultados_e[11].acreditado_ns.get(track_id, 0)
            - resultados_e[9].acreditado_ns.get(track_id, 0)
            for track_id in resultados_e[11].acreditado_ns
        },
    }
    escenarios["E_timestamp_no_monotonico"] = {
        "descripcion": "Un fotograma retrocede 50 ms; se observan los resets existentes.",
        "perfil": "c2",
        "observado": observado_e,
    }

    zonas = cargar_zonas_ficticias()
    resultados_f_con = procesar_escenario(
        construir_runtime(zonas=zonas), escenario_zonas()
    )
    resultados_f_sin = procesar_escenario(construir_runtime(), escenario_zonas())
    observado_f = _observado(resultados_f_con)
    observado_f["comparacion_sin_zonas"] = {
        "acreditado_final_ns": {
            str(track_id): valor
            for track_id, valor in resultados_f_sin[-1].acreditado_ns.items()
        }
    }
    escenarios["F_zonas_opcionales"] = {
        "descripcion": (
            "Zonas S31 ficticias explícitas: contacto en cama abstiene; sin "
            "zonas, los dos tracks acreditan."
        ),
        "perfil": "c2",
        "observado": observado_f,
    }

    return {
        "fase": "S37-F0/F1",
        "adaptador": "experiments/s37/adaptador_runtime_s37.py",
        "perfil_por_defecto": PERFIL_POR_DEFECTO,
        "perfiles": {nombre: str(ruta.relative_to(RAIZ)) for nombre, ruta in PERFILES.items()},
        "zonas_por_defecto": None,
        "fuente": {
            "tipo": "detecciones sintéticas deterministas",
            "fps": FPS_SINTETICO,
            "paso_ns": PASO_NS,
            "epoch_ns": EPOCH_NS,
            "sin_camara": True,
            "sin_modelo": True,
            "sin_cache": True,
        },
        "auditoria": [dict(entrada) for entrada in AUDITORIA],
        "resumen_auditoria": RESUMEN_AUDITORIA,
        "escenarios": escenarios,
    }


def escribir_payload(ruta: Path = SALIDA_ESCENARIOS) -> Path:
    """Ejecuta los escenarios y escribe el payload JSON en ``ruta``."""
    payload = ejecutar_escenarios()
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return ruta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Adaptador runtime opt-in S37: motor sombra + permanencia reales "
            "sobre fuentes simuladas."
        )
    )
    parser.add_argument("--salida", type=Path, default=SALIDA_ESCENARIOS)
    args = parser.parse_args(argv)
    ruta = escribir_payload(args.salida)
    print(f"payload escrito en {ruta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
