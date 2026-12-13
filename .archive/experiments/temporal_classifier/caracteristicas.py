"""Causal per-track temporal features from cached YOLO pose detections.

Design rules (see README.md in this directory):

* Only observations up to the end of the supplied history are used. The
  caller decides the window end; this module never looks into the future.
* Positions and displacements are normalized by a constant body scale for
  the window (median torso length, falling back to median box height), so
  features are comparable across distances and cameras as far as 2D allows.
* Undefined values stay ``NaN`` instead of being silently replaced by 0;
  imputation belongs inside the classifier pipeline, fitted per fold.
* Nothing here changes the deployed rule engine: posture and geometry are
  reused through read-only imports from ``entrega_v2``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import statistics

from entrega_v2.contracts import Detection
from entrega_v2.reglas.clasificador_postura import Posture, classify_posture
from entrega_v2.reglas.configuracion import PostureRuleSettings


# Body keypoints used for confidence/availability summaries (COCO-17).
_INDICES_CUERPO = (5, 6, 11, 12, 13, 14, 15, 16)
_NAN = float("nan")


@dataclass(frozen=True)
class ObservacionPose:
    """One pose observation of one track at one instant."""

    event_ns: int
    detection: Detection
    continuo: bool = True
    hits: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.event_ns, bool) or not isinstance(self.event_ns, int):
            raise ValueError("event_ns debe ser un entero")
        if self.event_ns < 0:
            raise ValueError("event_ns no puede ser negativo")
        if isinstance(self.hits, bool) or self.hits < 1:
            raise ValueError("hits debe ser un entero positivo")


def _resumir_serie(nombre, valores, tiempos, salida) -> None:
    pares = [
        (float(t), float(v))
        for t, v in zip(tiempos, valores)
        if v is not None and math.isfinite(v)
    ]
    if not pares:
        for sufijo in ("media", "min", "max", "std", "rango", "delta", "pendiente", "vel_abs_media"):
            salida[f"{nombre}_{sufijo}"] = _NAN
        salida[f"{nombre}_cobertura"] = 0.0
        return
    ts = [p[0] for p in pares]
    vs = [p[1] for p in pares]
    salida[f"{nombre}_media"] = statistics.fmean(vs)
    salida[f"{nombre}_min"] = min(vs)
    salida[f"{nombre}_max"] = max(vs)
    salida[f"{nombre}_std"] = statistics.pstdev(vs) if len(vs) > 1 else 0.0
    salida[f"{nombre}_rango"] = max(vs) - min(vs)
    salida[f"{nombre}_delta"] = vs[-1] - vs[0]
    salida[f"{nombre}_pendiente"] = _pendiente(ts, vs)
    salida[f"{nombre}_vel_abs_media"] = _velocidad_abs_media(ts, vs)
    salida[f"{nombre}_cobertura"] = len(pares) / max(1, len(valores))


def _pendiente(ts, vs) -> float:
    if len(ts) < 2:
        return _NAN
    media_t = statistics.fmean(ts)
    media_v = statistics.fmean(vs)
    denominador = sum((t - media_t) ** 2 for t in ts)
    if denominador <= 0:
        return _NAN
    return sum((t - media_t) * (v - media_v) for t, v in zip(ts, vs)) / denominador


def _velocidad_abs_media(ts, vs) -> float:
    pares = list(zip(ts, vs))
    velocidades = [
        abs(v2 - v1) / (t2 - t1)
        for (t1, v1), (t2, v2) in zip(pares, pares[1:])
        if t2 > t1
    ]
    return statistics.fmean(velocidades) if velocidades else _NAN


def _derivada(valores, tiempos):
    """Velocidades entre observaciones consecutivas válidas (por segundo)."""
    salida = []
    tiempos_salida = []
    pares = list(zip(tiempos, valores))
    for (t1, v1), (t2, v2) in zip(pares, pares[1:]):
        if v1 is None or v2 is None or t2 <= t1:
            continue
        salida.append(float(v2 - v1) / (float(t2) - float(t1)))
        tiempos_salida.append(float(t2))
    return salida, tiempos_salida


def _descenso_maximo(valores) -> float:
    """Largest rise from a previous minimum (image y grows downwards)."""
    utiles = [float(v) for v in valores if v is not None and math.isfinite(v)]
    if len(utiles) < 2:
        return _NAN
    minimo_previo = utiles[0]
    maximo = 0.0
    for valor in utiles[1:]:
        maximo = max(maximo, valor - minimo_previo)
        minimo_previo = min(minimo_previo, valor)
    return maximo


def _media_lados(lado_a, lado_b):
    valores = [v for v in (lado_a, lado_b) if v is not None]
    return statistics.fmean(valores) if valores else None


def extraer_caracteristicas_track(
    observaciones,
    *,
    ajustes_postura: PostureRuleSettings | None = None,
    confianza_minima: float = 0.15,
) -> dict[str, float]:
    """Aggregate causal features for one track history.

    ``observaciones`` is a sequence of :class:`ObservacionPose` (any order;
    they are sorted by ``event_ns``). The returned dict has a fixed schema
    for every non-empty history, with ``NaN`` for undefined statistics.
    """
    ordenadas = sorted(observaciones, key=lambda o: o.event_ns)
    if not ordenadas:
        raise ValueError("se necesita al menos una observación del track")
    tiempos = [(o.event_ns - ordenadas[0].event_ns) / 1e9 for o in ordenadas]

    filas = []
    torsos = []
    for observacion in ordenadas:
        clasificacion = classify_posture(
            observacion.detection,
            confidence_threshold=confianza_minima,
            settings=ajustes_postura,
        )
        rasgos = clasificacion.features
        lados = (rasgos.left, rasgos.right)
        torso = _media_lados(
            lados[0].torso_length_px if lados[0].shoulder is not None else None,
            lados[1].torso_length_px if lados[1].shoulder is not None else None,
        )
        if torso is not None:
            torsos.append(torso)
        confianzas_cuerpo = [
            observacion.detection.keypoints[i].confidence for i in _INDICES_CUERPO
        ]
        caderas = [lado.hip for lado in lados if lado.hip is not None]
        hombros = [lado.shoulder for lado in lados if lado.shoulder is not None]
        filas.append(
            {
                "postura": clasificacion.posture,
                "tronco_deg": _media_lados(lados[0].trunk_angle_deg, lados[1].trunk_angle_deg),
                "cadera_deg": _media_lados(lados[0].hip_angle_deg, lados[1].hip_angle_deg),
                "rodilla_deg": _media_lados(lados[0].knee_angle_deg, lados[1].knee_angle_deg),
                "muslo_deg": _media_lados(lados[0].thigh_angle_deg, lados[1].thigh_angle_deg),
                "desacuerdo_tronco_deg": (
                    abs(lados[0].trunk_angle_deg - lados[1].trunk_angle_deg)
                    if lados[0].trunk_angle_deg is not None
                    and lados[1].trunk_angle_deg is not None
                    else None
                ),
                "aspecto_caja": rasgos.bbox_aspect_ratio,
                "altura_caja_px": rasgos.bbox_height_px,
                "torso_px": torso,
                "cadera_y_px": statistics.fmean(p[1] for p in caderas) if caderas else None,
                "hombro_y_px": statistics.fmean(p[1] for p in hombros) if hombros else None,
                "conf_media_cuerpo": statistics.fmean(confianzas_cuerpo),
                "conf_min_cuerpo": min(confianzas_cuerpo),
                "frac_keypoints_fiables": sum(
                    c >= confianza_minima for c in confianzas_cuerpo
                )
                / len(confianzas_cuerpo),
            }
        )

    alturas = [f["altura_caja_px"] for f in filas if f["altura_caja_px"]]
    escala = statistics.median(torsos) if torsos else (
        statistics.median(alturas) if alturas else _NAN
    )
    if not math.isfinite(escala) or escala <= 0:
        escala = _NAN

    caracteristicas: dict[str, float] = {}
    n = len(ordenadas)
    caracteristicas["n_obs"] = float(n)
    caracteristicas["duracion_s"] = float(tiempos[-1] - tiempos[0]) if n > 1 else 0.0
    dts = [b - a for a, b in zip(tiempos, tiempos[1:])]
    caracteristicas["dt_medio_s"] = statistics.fmean(dts) if dts else _NAN
    caracteristicas["dt_max_s"] = max(dts) if dts else 0.0
    caracteristicas["n_huecos_gt_250ms"] = float(sum(dt > 0.25 for dt in dts))
    caracteristicas["n_huecos_gt_750ms"] = float(sum(dt > 0.75 for dt in dts))
    caracteristicas["frac_continuos"] = sum(o.continuo for o in ordenadas) / n
    caracteristicas["hits_max"] = float(max(o.hits for o in ordenadas))
    caracteristicas["hits_final"] = float(ordenadas[-1].hits)

    for postura in Posture:
        caracteristicas[f"frac_{postura.value.lower()}"] = sum(
            f["postura"] is postura for f in filas
        ) / n
    caracteristicas["persistencia_tumbado_max_s"] = _racha_maxima(
        [f["postura"] for f in filas], tiempos, Posture.LYING
    )
    caracteristicas["persistencia_unknown_max_s"] = _racha_maxima(
        [f["postura"] for f in filas], tiempos, Posture.UNKNOWN
    )
    transiciones = _contar_transiciones([f["postura"] for f in filas])
    caracteristicas.update({f"transiciones_{k}": float(v) for k, v in transiciones.items()})

    series = {
        "tronco_deg": [f["tronco_deg"] for f in filas],
        "cadera_deg": [f["cadera_deg"] for f in filas],
        "rodilla_deg": [f["rodilla_deg"] for f in filas],
        "muslo_deg": [f["muslo_deg"] for f in filas],
        "desacuerdo_tronco_deg": [f["desacuerdo_tronco_deg"] for f in filas],
        "aspecto_caja": [f["aspecto_caja"] for f in filas],
        "conf_media_cuerpo": [f["conf_media_cuerpo"] for f in filas],
        "conf_min_cuerpo": [f["conf_min_cuerpo"] for f in filas],
        "frac_keypoints_fiables": [f["frac_keypoints_fiables"] for f in filas],
        "torso_rel_caja": [
            (f["torso_px"] / f["altura_caja_px"])
            if f["torso_px"] is not None and f["altura_caja_px"]
            else None
            for f in filas
        ],
        "altura_caja_rel": [
            (f["altura_caja_px"] / escala)
            if f["altura_caja_px"] is not None and math.isfinite(escala)
            else None
            for f in filas
        ],
        "cadera_y_rel": [
            (f["cadera_y_px"] / escala)
            if f["cadera_y_px"] is not None and math.isfinite(escala)
            else None
            for f in filas
        ],
        "hombro_y_rel": [
            (f["hombro_y_px"] / escala)
            if f["hombro_y_px"] is not None and math.isfinite(escala)
            else None
            for f in filas
        ],
    }
    for nombre, valores in series.items():
        _resumir_serie(nombre, valores, tiempos, caracteristicas)

    caracteristicas["descenso_cadera_max_rel"] = _descenso_maximo(series["cadera_y_rel"])
    caracteristicas["descenso_hombro_max_rel"] = _descenso_maximo(series["hombro_y_rel"])
    for nombre in ("cadera_y_rel", "hombro_y_rel"):
        velocidades, tiempos_vel = _derivada(series[nombre], tiempos)
        if velocidades:
            caracteristicas[f"{nombre}_vel_abs_max"] = max(abs(v) for v in velocidades)
            aceleraciones, _ = _derivada(velocidades, tiempos_vel)
            caracteristicas[f"{nombre}_acel_abs_media"] = (
                statistics.fmean(abs(a) for a in aceleraciones) if aceleraciones else _NAN
            )
        else:
            caracteristicas[f"{nombre}_vel_abs_max"] = _NAN
            caracteristicas[f"{nombre}_acel_abs_media"] = _NAN

    # Movimiento posterior a la primera postura tumbada: una persona que se
    # tumba voluntariamente y se incorpora/sigue moviéndose no se comporta
    # igual que quien queda en el suelo tras una caída.
    indice_tumbado = next(
        (i for i, f in enumerate(filas) if f["postura"] is Posture.LYING), None
    )
    if indice_tumbado is None:
        caracteristicas["movimiento_post_tumbado_rel_s"] = _NAN
        caracteristicas["frac_tumbado_tras_primer_tumbado"] = 0.0
        caracteristicas["recuperacion_tras_tumbado"] = 0.0
    else:
        posteriores = filas[indice_tumbado:]
        caracteristicas["frac_tumbado_tras_primer_tumbado"] = sum(
            f["postura"] is Posture.LYING for f in posteriores
        ) / len(posteriores)
        caracteristicas["recuperacion_tras_tumbado"] = float(
            any(f["postura"] in (Posture.STANDING, Posture.SITTING) for f in posteriores[1:])
        )
        velocidades, _ = _derivada(
            [f["cadera_y_px"] for f in posteriores], tiempos[indice_tumbado:]
        )
        if velocidades and math.isfinite(escala):
            caracteristicas["movimiento_post_tumbado_rel_s"] = statistics.fmean(
                abs(v) for v in velocidades
            ) / escala
        else:
            caracteristicas["movimiento_post_tumbado_rel_s"] = _NAN

    return caracteristicas


def _racha_maxima(posturas, tiempos, objetivo) -> float:
    mejor = 0.0
    inicio = None
    for indice, postura in enumerate(posturas):
        if postura is objetivo:
            if inicio is None:
                inicio = indice
            mejor = max(mejor, tiempos[indice] - tiempos[inicio])
        else:
            inicio = None
    return float(mejor)


def _contar_transiciones(posturas) -> dict[str, int]:
    conteos = {
        "total": 0,
        "de_pie_a_tumbado": 0,
        "sentado_a_tumbado": 0,
        "tumbado_a_de_pie": 0,
        "tumbado_a_sentado": 0,
        "a_desconocido": 0,
    }
    for anterior, siguiente in zip(posturas, posturas[1:]):
        if anterior is siguiente:
            continue
        conteos["total"] += 1
        clave = (anterior, siguiente)
        if clave == (Posture.STANDING, Posture.LYING):
            conteos["de_pie_a_tumbado"] += 1
        elif clave == (Posture.SITTING, Posture.LYING):
            conteos["sentado_a_tumbado"] += 1
        elif clave == (Posture.LYING, Posture.STANDING):
            conteos["tumbado_a_de_pie"] += 1
        elif clave == (Posture.LYING, Posture.SITTING):
            conteos["tumbado_a_sentado"] += 1
        if siguiente is Posture.UNKNOWN:
            conteos["a_desconocido"] += 1
    return conteos
