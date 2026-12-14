"""Geometría local y criterio de postura.

Traduce una detección a un estado por fotograma sin adaptar nada a la sala:
todo el fotograma cuenta como suelo, así que no hay polígonos ni exclusiones de
muebles que consultar. La decisión la toma la postura, combinando aspecto de
caja, orientación del tronco y, para `CLEAR_UPRIGHT`, evidencia positiva de
extensión de pierna. Fuera de la postura de suelo no implica estar erguido: sin
evidencia, `UNKNOWN`.

Los umbrales llegan explícitos en `GeometryCriteria`. `kconf` se usa aquí
como criterio local de calidad de puntos; el adaptador de pose no filtra.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from fallmonitor.config import GeometryThresholds
from fallmonitor.contracts import Detection, Keypoint, Observation, State

# Índices COCO-17 usados: hombros 5-6, caderas 11-12, rodillas 13-14,
# tobillos 15-16.
HOMBRO_IZQUIERDO, HOMBRO_DERECHO = 5, 6
CADERA_IZQUIERDA, CADERA_DERECHA = 11, 12
PUNTOS_TRONCO = (HOMBRO_IZQUIERDO, HOMBRO_DERECHO, CADERA_IZQUIERDA, CADERA_DERECHA)
LADOS_PIERNA = ((CADERA_IZQUIERDA, 13, 15), (CADERA_DERECHA, 14, 16))


class GeometryError(ValueError):
    """Criterios inutilizables para decidir la postura."""


@dataclass(frozen=True)
class GeometryCriteria:
    """Umbrales explícitos; ningún valor se hereda de otra aplicación."""

    min_trunk_keypoint_conf: float
    min_leg_keypoint_conf: float
    box_aspect_min: float
    trunk_angle_max_deg: float
    min_leg_extension_deg: float
    min_association_iou: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.min_trunk_keypoint_conf <= 1.0:
            raise GeometryError("min_trunk_keypoint_conf debe estar en [0, 1]")
        if not 0.0 <= self.min_leg_keypoint_conf <= 1.0:
            raise GeometryError("min_leg_keypoint_conf debe estar en [0, 1]")
        if self.box_aspect_min <= 0.0:
            raise GeometryError("box_aspect_min debe ser positivo")
        if not 0.0 < self.trunk_angle_max_deg <= 90.0:
            raise GeometryError("trunk_angle_max_deg debe estar en (0, 90]")
        if not 0.0 <= self.min_leg_extension_deg <= 180.0:
            raise GeometryError("min_leg_extension_deg debe estar en [0, 180]")
        if not 0.0 < self.min_association_iou <= 1.0:
            raise GeometryError("min_association_iou debe estar en (0, 1]")

    @classmethod
    def from_thresholds(cls, umbrales: GeometryThresholds) -> "GeometryCriteria":
        """Copia los umbrales que declara el perfil."""
        return cls(
            min_trunk_keypoint_conf=umbrales.min_trunk_keypoint_conf,
            min_leg_keypoint_conf=umbrales.min_leg_keypoint_conf,
            box_aspect_min=umbrales.box_aspect_min,
            trunk_angle_max_deg=umbrales.trunk_angle_max_deg,
            min_leg_extension_deg=umbrales.min_leg_extension_deg,
            min_association_iou=umbrales.min_association_iou,
        )


# Umbrales de los visores, usados cuando el perfil no declara `geometry`.
# Son provisionales: permiten arrancar sin calibrar nada y no se presentan
# como equivalentes a una calibración.
CRITERIOS_AGNOSTICOS = GeometryCriteria(
    min_trunk_keypoint_conf=0.5,
    min_leg_keypoint_conf=0.5,
    box_aspect_min=1.1,
    trunk_angle_max_deg=60.0,
    min_leg_extension_deg=160.0,
    min_association_iou=0.3,
)


# -- continuidad y postura ------------------------------------------------


def intersection_over_union(
    caja_a: tuple[float, float, float, float],
    caja_b: tuple[float, float, float, float],
) -> float:
    """IoU entre dos cajas **de persona**; solo sirve para continuidad."""
    ax1, ay1, ax2, ay2 = caja_a
    bx1, by1, bx2, by2 = caja_b
    ancho = min(ax2, bx2) - max(ax1, bx1)
    alto = min(ay2, by2) - max(ay1, by1)
    if ancho <= 0.0 or alto <= 0.0:
        return 0.0
    interseccion = ancho * alto
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - interseccion
    return interseccion / union if union > 0.0 else 0.0


def _fiable(punto: Keypoint, minimo: float) -> bool:
    return punto.confidence >= minimo


def _media(a: Keypoint, b: Keypoint) -> tuple[float, float]:
    return ((a.x + b.x) / 2.0, (a.y + b.y) / 2.0)


def trunk_angle_from_vertical_deg(
    deteccion: Detection, min_conf: float
) -> float | None:
    """Ángulo del tronco respecto a la vertical, o None sin puntos fiables.

    Tronco = hombros medios -> caderas medias. Ángulo = atan2(|dx|, |dy|).
    """
    if not all(
        _fiable(deteccion.keypoints[indice], min_conf) for indice in PUNTOS_TRONCO
    ):
        return None
    hombros = _media(
        deteccion.keypoints[HOMBRO_IZQUIERDO], deteccion.keypoints[HOMBRO_DERECHO]
    )
    caderas = _media(
        deteccion.keypoints[CADERA_IZQUIERDA], deteccion.keypoints[CADERA_DERECHA]
    )
    dx = caderas[0] - hombros[0]
    dy = caderas[1] - hombros[1]
    if dx == 0.0 and dy == 0.0:
        return None
    return math.degrees(math.atan2(abs(dx), abs(dy)))


def _angulo_en_vertice(
    a: tuple[float, float], vertice: tuple[float, float], b: tuple[float, float]
) -> float | None:
    ux, uy = a[0] - vertice[0], a[1] - vertice[1]
    vx, vy = b[0] - vertice[0], b[1] - vertice[1]
    norma_u = math.hypot(ux, uy)
    norma_v = math.hypot(vx, vy)
    if norma_u == 0.0 or norma_v == 0.0:
        return None
    coseno = max(-1.0, min(1.0, (ux * vx + uy * vy) / (norma_u * norma_v)))
    return math.degrees(math.acos(coseno))


def leg_extension(
    deteccion: Detection, min_conf: float, min_extension_deg: float
) -> bool | None:
    """¿Algún lado fiable muestra la pierna extendida?

    `None` si no hay ningún lado con los tres puntos fiables: sin evidencia
    no se puede afirmar que la persona esté erguida.
    """
    algun_lado_fiable = False
    for cadera, rodilla, tobillo in LADOS_PIERNA:
        puntos = [deteccion.keypoints[indice] for indice in (cadera, rodilla, tobillo)]
        if not all(_fiable(punto, min_conf) for punto in puntos):
            continue
        algun_lado_fiable = True
        cadera_p, rodilla_p, tobillo_p = (
            (punto.x, punto.y) for punto in puntos
        )
        angulo = _angulo_en_vertice(cadera_p, rodilla_p, tobillo_p)
        if angulo is not None and angulo >= min_extension_deg:
            return True
    return False if algun_lado_fiable else None


class GeometryEvaluator:
    """Evalúa detecciones de una sesión y asigna claves de episodio locales.

    La continuidad es observada, no identidad certificada: se acepta una
    detección única y se compara con la última caja válida mediante IoU.
    Cero o varias detecciones, o un salto de caja, dan `UNKNOWN` con motivo.
    """

    def __init__(self, criteria: GeometryCriteria) -> None:
        self._criteria = criteria
        self._episode_counter = 0
        self._episode_key: str | None = None
        self._last_bbox: tuple[float, float, float, float] | None = None

    def reset(self) -> None:
        """Descarta la continuidad local (nueva sesión o reinicio)."""
        self._episode_key = None
        self._last_bbox = None

    def _nuevo_episodio(self) -> str:
        self._episode_counter += 1
        self._episode_key = f"ep-{self._episode_counter}"
        return self._episode_key

    def _romper_asociacion(self) -> str:
        """Descarta continuidad y devuelve una clave que el temporizador vea
        distinta de la anterior."""
        self._last_bbox = None
        self._episode_key = None
        clave = self._nuevo_episodio()
        self._episode_key = None
        return clave

    def observe(
        self,
        *,
        event_ns: int,
        session_id: str,
        detections: tuple[Detection, ...] | list[Detection],
    ) -> Observation:
        """Clasifica las detecciones del fotograma y devuelve la observación de postura."""
        detecciones = tuple(detections)

        if not detecciones:
            return Observation(
                event_ns=event_ns,
                session_id=session_id,
                episode_key=self._episode_key or "sin-asociacion",
                state=State.UNKNOWN,
                reason="sin_deteccion",
            )
        if len(detecciones) > 1:
            # Varias personas no son una pérdida breve de la misma pose:
            # hay evidencia de cambio de objetivo y la asociación se rompe.
            clave = self._romper_asociacion()
            return Observation(
                event_ns=event_ns,
                session_id=session_id,
                episode_key=clave,
                state=State.UNKNOWN,
                reason="multiples_detecciones",
            )

        deteccion = detecciones[0]
        if self._last_bbox is not None:
            iou = intersection_over_union(self._last_bbox, deteccion.bbox)
            if iou < self._criteria.min_association_iou:
                # Cambio de objetivo: se rompe el episodio antes de avisar.
                clave = self._romper_asociacion()
                return Observation(
                    event_ns=event_ns,
                    session_id=session_id,
                    episode_key=clave,
                    state=State.UNKNOWN,
                    reason="continuidad_rechazada",
                )

        self._last_bbox = deteccion.bbox
        if self._episode_key is None:
            self._nuevo_episodio()

        estado, motivo = self._postura(deteccion)
        return Observation(
            event_ns=event_ns,
            session_id=session_id,
            episode_key=self._episode_key or "sin-asociacion",
            state=estado,
            reason=motivo,
        )

    def _postura(self, deteccion: Detection) -> tuple[State, str | None]:
        tronco = trunk_angle_from_vertical_deg(
            deteccion, self._criteria.min_trunk_keypoint_conf
        )
        if tronco is None:
            return State.UNKNOWN, "tronco_no_fiable"

        aspecto = deteccion.width / deteccion.height
        tumbado = (
            aspecto >= self._criteria.box_aspect_min
            and tronco > self._criteria.trunk_angle_max_deg
        )
        if tumbado:
            return State.FLOOR, None

        de_pie = (
            aspecto < self._criteria.box_aspect_min
            and tronco <= self._criteria.trunk_angle_max_deg
        )
        if not de_pie:
            return State.CLEAR_OTHER, "postura_no_concluyente"

        extension = leg_extension(
            deteccion,
            self._criteria.min_leg_keypoint_conf,
            self._criteria.min_leg_extension_deg,
        )
        if extension is None:
            return State.UNKNOWN, "extension_no_observable"
        if extension:
            return State.CLEAR_UPRIGHT, None
        return State.CLEAR_OTHER, "sin_extension_pierna"
