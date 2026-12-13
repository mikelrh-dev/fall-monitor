"""Zonas de superficie por cámara (experimental, S31).

Implementa el mecanismo diseñado en `experiments/permanencia/README.md`
(§«Diseño futuro: zonas por cámara»): polígonos normalizados por cámara,
estimación de contacto del cuerpo con una zona y abstención cuando la
evidencia no es concluyente.

El módulo es experimental y nace desactivado. Nada lo cablea al visor ni a
la permanencia activa: `EvaluadorConZonas` solo interviene cuando recibe una
`ZonasSuperficieConfig`; sin ella devuelve la observación del evaluador base
sin tocar un solo campo.

La abstención se expresa como `State.UNKNOWN`: no acredita tiempo y el
temporizador de permanencia ya interpreta la duda breve sin sumar el
intervalo. El único nombre de zona que acredita permanencia es `ZONA_SUELO`.

Los polígonos del ejemplo versionado son ficticios: no describen ninguna
cámara real y no permiten afirmar eficacia de campo.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

from fallmonitor.contracts import Detection, Observation, State

ZONA_SUELO = "suelo"

# Confianza mínima de un tobillo para que cuente como punto de contacto.
UMBRAL_CONFIANZA_CONTACTO = 0.3

# Índices COCO-17 de los tobillos, los puntos más bajos de la pose de apoyo.
TOBILLO_IZQUIERDO, TOBILLO_DERECHO = 15, 16


@dataclass(frozen=True)
class ZonasSuperficieConfig:
    """Zonas de una cámara fija, en coordenadas normalizadas [0, 1]².

    `camera_id` y `scene_hash` identifican la instalación y la vista para la
    que se calibraron los polígonos. `poligonos` asocia cada nombre de zona
    con uno o varios polígonos; un punto puede caer en más de una zona si los
    polígonos se solapan, y ese solape es una ambigüedad, no una prioridad.
    """

    camera_id: str
    scene_hash: str
    image_size: tuple[int, int]
    poligonos: Mapping[str, tuple[tuple[tuple[float, float], ...], ...]]

    def __post_init__(self) -> None:
        if not isinstance(self.camera_id, str) or not self.camera_id.strip():
            raise ValueError("camera_id debe ser un texto no vacío")
        if not isinstance(self.scene_hash, str) or not self.scene_hash.strip():
            raise ValueError("scene_hash debe ser un texto no vacío")

        if (
            not isinstance(self.image_size, tuple)
            or len(self.image_size) != 2
            or any(
                not isinstance(valor, int)
                or isinstance(valor, bool)
                or valor <= 0
                for valor in self.image_size
            )
        ):
            raise ValueError(
                "image_size debe ser una tupla (ancho, alto) con enteros positivos"
            )

        if not isinstance(self.poligonos, Mapping) or not self.poligonos:
            raise ValueError("poligonos debe declarar al menos una zona")
        for zona, poligonos in self.poligonos.items():
            if not isinstance(zona, str) or not zona:
                raise ValueError("cada zona debe tener un nombre de texto no vacío")
            if not isinstance(poligonos, tuple) or not poligonos:
                raise ValueError(
                    f"la zona {zona!r} debe declarar al menos un polígono"
                )
            for indice, poligono in enumerate(poligonos):
                if not isinstance(poligono, tuple) or len(poligono) < 3:
                    raise ValueError(
                        f"el polígono {indice} de la zona {zona!r} necesita "
                        "al menos 3 puntos"
                    )
                for punto in poligono:
                    if not isinstance(punto, tuple) or len(punto) != 2:
                        raise ValueError(
                            f"punto inválido en la zona {zona!r}: {punto!r}"
                        )
                    for valor in punto:
                        if (
                            not isinstance(valor, (int, float))
                            or isinstance(valor, bool)
                            or not math.isfinite(valor)
                            or not 0.0 <= valor <= 1.0
                        ):
                            raise ValueError(
                                f"coordenada fuera de [0, 1]² en la zona "
                                f"{zona!r}: {punto!r}"
                            )

    @classmethod
    def desde_dict(cls, datos: Mapping[str, object]) -> "ZonasSuperficieConfig":
        """Construye la configuración desde el objeto JSON ya decodificado.

        Claves obligatorias: `camera_id`, `scene_hash`, `image_size` y
        `poligonos`. `descripcion` es opcional y se ignora; cualquier otra
        clave se rechaza para que una errata no pase en silencio.

        Cada zona acepta una lista de polígonos o, por comodidad, un único
        polígono como lista de puntos.
        """
        if not isinstance(datos, Mapping):
            raise ValueError("la configuración de zonas debe ser un objeto JSON")

        obligatorias = ("camera_id", "scene_hash", "image_size", "poligonos")
        opcionales = ("descripcion",)
        desconocidas = sorted(set(datos) - set(obligatorias) - set(opcionales))
        if desconocidas:
            raise ValueError(
                "claves no reconocidas en la configuración de zonas: "
                + ", ".join(str(clave) for clave in desconocidas)
            )
        faltan = [clave for clave in obligatorias if clave not in datos]
        if faltan:
            raise ValueError(
                "faltan claves obligatorias en la configuración de zonas: "
                + ", ".join(faltan)
            )

        descripcion = datos.get("descripcion")
        if descripcion is not None and not isinstance(descripcion, str):
            raise ValueError("descripcion debe ser texto")

        image_size = datos["image_size"]
        if not isinstance(image_size, (list, tuple)) or len(image_size) != 2:
            raise ValueError(
                "image_size debe ser [ancho, alto] con enteros positivos"
            )

        return cls(
            camera_id=datos["camera_id"],
            scene_hash=datos["scene_hash"],
            image_size=(image_size[0], image_size[1]),
            poligonos=_poligonos_desde_json(datos["poligonos"]),
        )


def _es_punto(valor: object) -> bool:
    return (
        isinstance(valor, (list, tuple))
        and len(valor) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valor)
    )


def _punto_desde_json(valor: object, zona: str) -> tuple[float, float]:
    if not isinstance(valor, (list, tuple)) or len(valor) != 2:
        raise ValueError(f"punto inválido en la zona {zona!r}: {valor!r}")
    return (valor[0], valor[1])


def _poligonos_desde_json(
    valor: object,
) -> dict[str, tuple[tuple[tuple[float, float], ...], ...]]:
    if not isinstance(valor, Mapping) or not valor:
        raise ValueError("poligonos debe ser un objeto JSON con al menos una zona")

    poligonos: dict[str, tuple[tuple[tuple[float, float], ...], ...]] = {}
    for zona, bruto in valor.items():
        if not isinstance(zona, str) or not zona:
            raise ValueError(f"nombre de zona inválido: {zona!r}")
        if not isinstance(bruto, (list, tuple)) or not bruto:
            raise ValueError(
                f"la zona {zona!r} debe declarar al menos un polígono"
            )
        if _es_punto(bruto[0]):
            # Forma abreviada: la zona declara un único polígono.
            poligonos[zona] = (
                tuple(_punto_desde_json(punto, zona) for punto in bruto),
            )
        else:
            poligonos[zona] = tuple(
                tuple(_punto_desde_json(punto, zona) for punto in poligono)
                for poligono in bruto
            )
    return poligonos


def cargar_zonas_superficie(ruta: Path | str) -> ZonasSuperficieConfig:
    """Carga y valida una configuración de zonas desde un JSON UTF-8."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ValueError(f"no existe la configuración de zonas: {ruta}")
    try:
        datos = json.loads(ruta.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{ruta}: JSON inválido en la línea {error.lineno}: {error.msg}"
        ) from error
    return ZonasSuperficieConfig.desde_dict(datos)


def _en_segmento(
    x: float,
    y: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> bool:
    """¿El punto (x, y) está sobre el segmento (x1, y1)-(x2, y2)?"""
    if x1 == x2 and y1 == y2:
        # Arista degenerada: solo contiene su propio vértice.
        return x == x1 and y == y1
    cruz = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    if abs(cruz) > 1e-12:
        return False
    producto = (x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)
    if producto < 0.0:
        return False
    norma = (x2 - x1) ** 2 + (y2 - y1) ** 2
    return producto <= norma


def punto_en_poligono(
    x: float, y: float, poligono: tuple[tuple[float, float], ...] | list
) -> bool:
    """Pertenencia por lanzamiento de rayo; el borde cuenta como dentro."""
    dentro = False
    total = len(poligono)
    for indice in range(total):
        x1, y1 = poligono[indice]
        x2, y2 = poligono[(indice + 1) % total]
        if _en_segmento(x, y, x1, y1, x2, y2):
            return True
        if (y1 > y) != (y2 > y):
            corte_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < corte_x:
                dentro = not dentro
    return dentro


def zonas_de_punto(
    punto_norm: tuple[float, float], config: ZonasSuperficieConfig
) -> frozenset[str]:
    """Nombres de todas las zonas que contienen el punto normalizado.

    El conjunto puede tener varios nombres si los polígonos se solapan, y
    queda vacío si el punto cae fuera de todas las zonas.
    """
    x, y = punto_norm
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"punto no finito: {punto_norm!r}")
    zonas = {
        zona
        for zona, poligonos in config.poligonos.items()
        if any(punto_en_poligono(x, y, poligono) for poligono in poligonos)
    }
    return frozenset(zonas)


def zona_contacto(
    deteccion: Detection, config: ZonasSuperficieConfig
) -> str | None:
    """Zona de contacto inequívoca de la detección, o None si es ambigua.

    Puntos de contacto: los tobillos con confianza suficiente (si los hay) y
    siempre el centro inferior de la caja. Todos se normalizan con el
    `image_size` de la configuración.

    Devuelve un nombre de zona solo si ningún punto cae fuera de todas las
    zonas y todos coinciden en el mismo conjunto de exactamente una zona. Un
    punto en varias zonas solapadas, zonas mezcladas o un punto sin zona
    producen abstención (None): la evidencia no permite decidir.
    """
    ancho, alto = config.image_size
    puntos: list[tuple[float, float]] = []
    for indice in (TOBILLO_IZQUIERDO, TOBILLO_DERECHO):
        tobillo = deteccion.keypoints[indice]
        if tobillo.confidence >= UMBRAL_CONFIANZA_CONTACTO:
            puntos.append((tobillo.x / ancho, tobillo.y / alto))
    centro_x, centro_y = deteccion.bottom_center
    puntos.append((centro_x / ancho, centro_y / alto))

    conjuntos = [zonas_de_punto(punto, config) for punto in puntos]
    if any(not conjunto for conjunto in conjuntos):
        return None
    if all(conjunto == frozenset({ZONA_SUELO}) for conjunto in conjuntos):
        return ZONA_SUELO

    primero = conjuntos[0]
    if len(primero) == 1:
        zona = next(iter(primero))
        if zona != ZONA_SUELO and all(conjunto == primero for conjunto in conjuntos):
            return zona
    return None


class EvaluadorConZonas:
    """Envuelve un evaluador geométrico y añade zonas y abstenciones.

    Mantiene la misma interfaz que `GeometryEvaluator` (`observe` y `reset`)
    para poder inyectarse por `fabrica_evaluador` en `PermanenciaMultiTrack`.
    Sin configuración devuelve la observación base intacta; con configuración
    puede degradar a `State.UNKNOWN` (abstención: sin crédito de permanencia,
    duda breve que el temporizador ya sabe manejar) pero nunca cambia un
    estado por otro ni acredita zonas distintas de `ZONA_SUELO`.

    El interfaz del evaluador no transporta marca temporal: el umbral de
    movimiento se aplica al desplazamiento normalizado del centro de la caja
    entre observaciones consecutivas de esta misma instancia, no a una
    velocidad por segundo.
    """

    def __init__(
        self,
        evaluador_base,
        config: ZonasSuperficieConfig | None = None,
        *,
        camera_id_esperada: str | None = None,
        hash_escena_esperado: str | None = None,
        desplazamiento_max_norm: float | None = None,
    ) -> None:
        self._base = evaluador_base
        self._config = config
        self._camera_id_esperada = camera_id_esperada
        self._hash_escena_esperado = hash_escena_esperado
        if desplazamiento_max_norm is not None and (
            not isinstance(desplazamiento_max_norm, (int, float))
            or isinstance(desplazamiento_max_norm, bool)
            or not math.isfinite(desplazamiento_max_norm)
            or desplazamiento_max_norm < 0.0
        ):
            raise ValueError(
                "desplazamiento_max_norm debe ser un número finito no "
                "negativo o None"
            )
        self._desplazamiento_max_norm = desplazamiento_max_norm
        self._ultimo_centro: tuple[float, float] | None = None

    def reset(self) -> None:
        """Descarta la continuidad del evaluador base y el centro anterior."""
        self._base.reset()
        self._ultimo_centro = None

    def observe(
        self,
        *,
        event_ns: int,
        session_id: str,
        detections: tuple[Detection, ...] | list[Detection],
    ) -> Observation:
        observacion = self._base.observe(
            event_ns=event_ns, session_id=session_id, detections=detections
        )
        if self._config is None:
            return observacion

        if (
            self._camera_id_esperada is not None
            and self._camera_id_esperada != self._config.camera_id
        ):
            return replace(
                observacion, state=State.UNKNOWN, reason="camara_no_coincide"
            )
        if (
            self._hash_escena_esperado is not None
            and self._hash_escena_esperado != self._config.scene_hash
        ):
            return replace(
                observacion, state=State.UNKNOWN, reason="hash_escena_no_coincide"
            )

        detecciones = tuple(detections)
        if self._desplazamiento_max_norm is not None and len(detecciones) == 1:
            ancho, alto = self._config.image_size
            x1, y1, x2, y2 = detecciones[0].bbox
            centro = (
                (x1 + x2) / 2.0 / ancho,
                (y1 + y2) / 2.0 / alto,
            )
            anterior = self._ultimo_centro
            self._ultimo_centro = centro
            if anterior is not None:
                desplazamiento = math.hypot(
                    centro[0] - anterior[0], centro[1] - anterior[1]
                )
                if desplazamiento > self._desplazamiento_max_norm:
                    return replace(
                        observacion,
                        state=State.UNKNOWN,
                        reason="desplazamiento_excesivo",
                    )

        if observacion.state is State.FLOOR:
            if (
                len(detecciones) != 1
                or zona_contacto(detecciones[0], self._config) != ZONA_SUELO
            ):
                return replace(
                    observacion, state=State.UNKNOWN, reason="contacto_no_suelo"
                )
        return observacion
