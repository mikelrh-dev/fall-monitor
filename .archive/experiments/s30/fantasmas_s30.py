"""S30-F0: examen de separabilidad de fantasmas sin filtro por inmovilidad.

Diagnóstico reproducible (sin cambios en ``src/``, sin commits). Carga el
payload O3 de S25 (``o3_fantasmas_s24.json``) como definición congelada,
reproduce sus features sobre la caché definitiva con el visor ACTUAL
(``crear_motor_prueba`` = C2 de hoy) vía ``trazar_evento``, evalúa el combo
O3 **sin refitear** sobre los grupos de control publicados y mide familias
nuevas de features declaradas antes de medir.

Reglas del examen
-----------------
* Los 3 fantasmas conocidos son verdad de terreno manual del payload; los
  23 primarios caídos-quietos son controles etiquetados (personas reales).
* Los 77 secundarios multi no tienen etiqueta de persona/fantasma: son
  **abstención permanente**, nunca TP ni FP. Los 3 que caen dentro del combo
  O3 se reportan aparte.
* Los controles inmóviles reales salen de eventos ``not_fallen`` con la regla
  documentada en ``INMOVIL_*`` (declarada antes de aplicarla), sin etiquetado
  manual.
* El combo O3 se evalúa con sus umbrales verbatim del payload. No se ajusta
  ningún umbral tras ver los datos y no se hace barrido de umbrales: los
  rangos y solapes se reportan de forma descriptiva.

Diferencia temporal del visor
-----------------------------
O3 se ejecutó en S25 con el visor de entonces. Hoy el visor incluye los
cambios de S26-S29 (C2 y posteriores), así que las trazas actuales pueden
diferir de las de O3. La sección ``reproduccion_o3`` del JSON cuantifica esa
diferencia comparando, track a track, las features O3 recomputadas contra las
almacenadas. En los fantasmas conocidos la identidad de track y las features
O3 se reproducen exactamente (verificado en la ejecución).

Ejecución (desde la raíz del repo, CPU):
    python -B experiments/s30/fantasmas_s30.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (
    ROOT,
    ROOT / "src",
    ROOT / "scripts",
    ROOT / "experiments" / "s25_motor",
):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.analizar_fantasmas_o3 import (  # noqa: E402
    CACHE_DEFINITIVA_ID,
    RADIO_ESTATICO_PX,
    caracteristicas_track,
    longest_static_stretch,
)

O3_PAYLOAD = ROOT / "experiments" / "s25_motor" / "salidas" / "o3_fantasmas_s24.json"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SALIDA = ROOT / "experiments" / "s30" / "salidas" / "fantasmas_s30.json"
SPLIT = "train"

# Cadena COCO-17 usada en las familias nuevas: hombros (5,6), caderas
# (11,12), rodillas (13,14) y tobillos (15,16).
CADENA_KP = (5, 6, 11, 12, 13, 14, 15, 16)
UMBRAL_KP_BAJA = 0.5

# Regla de controles inmóviles reales DECLARADA ANTES DE MEDIR: track
# principal (más filas presentes; desempate por menor track_id) de un evento
# not_fallen con permanencia espacial >= 10 s y fracción STANDING >= 0.8.
INMOVIL_LONGEST_STATIC_NS = 10_000_000_000
INMOVIL_STANDING_FRACTION = 0.8
INMOVIL_MAX_EVENTOS = 60

CAMPOS_O3_COMPARADOS = (
    "n_present",
    "timestamp_span_s",
    "hits_max",
    "cx_range_px",
    "cy_range_px",
    "h_rel_range",
    "w_rel_range",
    "estab_standing_fraction",
    "longest_static_fraction",
    "path_before_longest_static_px",
    "det_conf_mean",
    "kp_conf_mean",
)
CAMPOS_NUEVOS = (
    "kp_cadena_mean",
    "kp_cadena_p10",
    "kp_cadena_min",
    "kp_cadena_fraccion_bajo_0_5",
    "kp_frame_min_mediana",
    "kp_frames_cadena_incompleta",
    "det_conf_media",
    "det_conf_min",
    "det_conf_max",
    "det_conf_rango",
    "cv_torso_izq",
    "cv_torso_der",
    "ratio_torso_mediana",
    "cv_cadera_rodilla_izq",
    "cv_cadera_rodilla_der",
    "cv_rodilla_tobillo_izq",
    "cv_rodilla_tobillo_der",
    "fraccion_frames_geometria_incompleta",
    "hits_max",
    "duracion_s",
    "fraccion_huecos",
    "longest_static_frames",
    "longest_static_fraction",
    "longest_static_span_s",
)
# Duplicados lógicos de features O3 (mismo valor con otro nombre) excluidos
# de la tabla de comparación para no repetir filas.
CAMPOS_NUEVOS_COMPARADOS = tuple(
    campo
    for campo in CAMPOS_NUEVOS
    if campo
    not in {
        "det_conf_media",  # = det_conf_mean de O3
        "hits_max",  # feature O3 con el mismo nombre
        "duracion_s",  # = timestamp_span_s de O3
        "longest_static_frames",  # feature O3 con el mismo nombre
        "longest_static_fraction",  # feature O3 con el mismo nombre
    }
)
CAMPOS_COMPARADOS = CAMPOS_O3_COMPARADOS + CAMPOS_NUEVOS_COMPARADOS

CAMPOS_O3_REGISTRO = (
    "n_present",
    "timestamp_span_s",
    "hits_max",
    "cx_range_px",
    "cy_range_px",
    "h_rel_range",
    "w_rel_range",
    "estab_standing_fraction",
    "estab_lying_fraction",
    "longest_static_frames",
    "longest_static_fraction",
    "longest_static_span_ns",
    "path_before_longest_static_px",
    "det_conf_mean",
    "kp_conf_mean",
)

CAMPOS_REPRODUCCION = (
    "n_present",
    "timestamp_span_s",
    "hits_max",
    "cx_range_px",
    "cy_range_px",
    "path_total_px",
    "path_mean_step_px",
    "max_centre_speed_px_s_derived",
    "w_rel_range",
    "h_rel_range",
    "estab_standing_fraction",
    "estab_lying_fraction",
    "n_transiciones_estabilizada",
    "longest_standing_run_estab_frames",
    "longest_static_frames",
    "longest_static_fraction",
    "path_first_half_px",
    "path_before_longest_static_px",
    "det_conf_mean",
    "kp_conf_mean",
)


# ---------------------------------------------------------------------------
# Helpers puros
# ---------------------------------------------------------------------------


def _presentes(valores: Sequence[Any]) -> list[float]:
    return [float(v) for v in valores if v is not None]


def cv(valores: Sequence[Any]) -> float | None:
    """Coeficiente de variación poblacional (pstdev/media).

    ``None`` si hay menos de 2 valores presentes o la media no es positiva.
    """
    vals = _presentes(valores)
    if len(vals) < 2:
        return None
    media = statistics.mean(vals)
    if media == 0:
        return None
    return statistics.pstdev(vals) / media


def ratio_mediana_pares(
    izquierda: Sequence[Any], derecha: Sequence[Any]
) -> float | None:
    """Mediana de izquierda/derecha por par alineado con ambos valores válidos."""
    ratios = [
        float(a) / float(b)
        for a, b in zip(izquierda, derecha)
        if a is not None and b is not None and float(b) > 0
    ]
    return statistics.median(ratios) if ratios else None


def percentil(valores: Sequence[Any], p: float) -> float | None:
    """Percentil con interpolación lineal; ``None`` si no hay valores."""
    vals = sorted(_presentes(valores))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    posicion = (len(vals) - 1) * p / 100.0
    inferior = int(posicion)
    superior = min(inferior + 1, len(vals) - 1)
    fraccion = posicion - inferior
    return vals[inferior] + (vals[superior] - vals[inferior]) * fraccion


def fraccion_bajo(valores: Sequence[Any], umbral: float) -> float | None:
    """Proporción estrictamente menor que ``umbral`` entre los valores presentes."""
    vals = _presentes(valores)
    if not vals:
        return None
    return sum(1 for v in vals if v < umbral) / len(vals)


def _resumen_valores(valores: Sequence[Any]) -> dict[str, Any]:
    vals = _presentes(valores)
    if not vals:
        return {"n": 0, "min": None, "max": None, "mediana": None}
    return {
        "n": len(vals),
        "min": min(vals),
        "max": max(vals),
        "mediana": statistics.median(vals),
    }


def veredicto_solape(
    fantasma: Sequence[Any], control: Sequence[Any]
) -> dict[str, Any]:
    """Comparación descriptiva de rangos fantasma vs un grupo.

    ``insufficient`` si algún grupo no tiene valores; ``overlaps`` si los
    rangos se cortan; ``disjoint-with-margin`` si están estrictamente
    separados. El ``gap`` y su valor relativo se reportan aparte: no se usa
    un umbral de margen elegido a posteriori para invertir el veredicto.
    """
    f = _presentes(fantasma)
    c = _presentes(control)
    detalle: dict[str, Any] = {
        "fantasma": _resumen_valores(f),
        "control": _resumen_valores(c),
        "gap": None,
        "gap_relativo": None,
    }
    if not f or not c:
        return {"veredicto": "insufficient", **detalle}
    fmin, fmax = min(f), max(f)
    cmin, cmax = min(c), max(c)
    if fmin <= cmax and cmin <= fmax:
        return {"veredicto": "overlaps", **detalle}
    gap = (cmin - fmax) if fmax < cmin else (fmin - cmax)
    escala = max((abs(v) for v in f + c), default=0.0) or 1.0
    return {
        "veredicto": "disjoint-with-margin",
        **detalle,
        "gap": gap,
        "gap_relativo": gap / escala,
    }


def evaluar_combo(
    feats: Mapping[str, Any], combo: Mapping[str, Mapping[str, float]]
) -> dict[str, Any]:
    """Evalúa un combo congelado ``campo -> {min?, max?}``.

    Un campo ausente o ``None`` cuenta como criterio incumplido (nunca como
    dentro por defecto).
    """
    por_criterio: dict[str, bool | None] = {}
    incumplidos: list[str] = []
    for campo, limites in combo.items():
        valor = feats.get(campo)
        if valor is None:
            por_criterio[campo] = None
            incumplidos.append(campo)
            continue
        ok = True
        if "min" in limites:
            ok = ok and float(valor) >= float(limites["min"])
        if "max" in limites:
            ok = ok and float(valor) <= float(limites["max"])
        por_criterio[campo] = ok
        if not ok:
            incumplidos.append(campo)
    return {
        "dentro": not incumplidos,
        "por_criterio": por_criterio,
        "criterios_incumplidos": incumplidos,
    }


def cumple_regla_inmovil(
    resumen: Mapping[str, Any],
    *,
    longest_static_ns: int = INMOVIL_LONGEST_STATIC_NS,
    standing: float = INMOVIL_STANDING_FRACTION,
) -> bool:
    """Regla documentada de inmovilidad sobre un resumen de track principal."""
    span = resumen.get("longest_static_span_ns")
    fraccion = resumen.get("estab_standing_fraction")
    if span is None or fraccion is None:
        return False
    return int(span) >= int(longest_static_ns) and float(fraccion) >= float(standing)


def seleccionar_inmoviles(
    resumenes: Sequence[Mapping[str, Any]],
    *,
    longest_static_ns: int = INMOVIL_LONGEST_STATIC_NS,
    standing: float = INMOVIL_STANDING_FRACTION,
    limite: int = INMOVIL_MAX_EVENTOS,
) -> list[dict[str, Any]]:
    """Controles inmóviles reales: regla documentada, orden y límite fijos.

    Recorre los resúmenes por ``event_id`` ascendente y conserva los primeros
    ``limite`` que cumplen ``longest_static_span_ns >= longest_static_ns`` y
    ``estab_standing_fraction >= standing``. Determinista por construcción.
    """
    elegidos: list[dict[str, Any]] = []
    for resumen in sorted(resumenes, key=lambda r: str(r.get("event_id"))):
        if cumple_regla_inmovil(
            resumen, longest_static_ns=longest_static_ns, standing=standing
        ):
            elegidos.append(dict(resumen))
            if limite is not None and len(elegidos) >= limite:
                break
    return elegidos


def construir_fila_decision(
    regla: Mapping[str, Any],
    grupos: Mapping[str, Sequence[Mapping[str, Any]]],
    sin_etiquetar: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fila de la tabla de decisión descriptiva.

    La barra predeclarada exige que los 3 fantasmas satisfagan la regla y que
    ningún control etiquetado la satisfaga. Los secundarios sin etiquetar se
    cuentan como abstención: si alguno la satisface, el estado es
    ``abstencion_sin_etiquetar`` y ``pasa_bar_estricto`` queda en ``False``.
    """
    predicado = regla["predicado"]
    satisfacen = {
        nombre: sum(1 for feats in features if predicado(feats))
        for nombre, features in grupos.items()
    }
    n_fantasmas = len(grupos.get("fantasma", ()))
    fantasmas_ok = satisfacen.get("fantasma", 0)
    controles_ok = sum(
        v for nombre, v in satisfacen.items() if nombre != "fantasma"
    )
    sin_etiquetar_ok = sum(1 for feats in sin_etiquetar if predicado(feats))
    if n_fantasmas == 0 or fantasmas_ok < n_fantasmas:
        estado = "no_retiene_fantasmas"
    elif controles_ok > 0:
        estado = "refutada_por_control_etiquetado"
    elif sin_etiquetar_ok > 0:
        estado = "abstencion_sin_etiquetar"
    else:
        estado = "pasa_bar"
    return {
        "regla": regla.get("nombre"),
        "descripcion": regla.get("descripcion"),
        "satisfacen_por_grupo": satisfacen,
        "fantasmas_ok": fantasmas_ok,
        "n_fantasmas": n_fantasmas,
        "controles_etiquetados_ok": controles_ok,
        "sin_etiquetar_ok": sin_etiquetar_ok,
        "n_sin_etiquetar": len(sin_etiquetar),
        "estado": estado,
        "pasa_bar_etiquetados": (
            n_fantasmas > 0
            and fantasmas_ok == n_fantasmas
            and controles_ok == 0
        ),
        "pasa_bar_estricto": (
            n_fantasmas > 0
            and fantasmas_ok == n_fantasmas
            and controles_ok == 0
            and sin_etiquetar_ok == 0
        ),
    }


def track_principal(por_track: Mapping[int, Sequence[Any]]) -> int | None:
    """Track más longevo del evento (más filas; desempate por menor id) - O3."""
    if not por_track:
        return None
    return sorted(por_track, key=lambda tid: (-len(por_track[tid]), tid))[0]


# ---------------------------------------------------------------------------
# Familias nuevas de features por track (filas presentes)
# ---------------------------------------------------------------------------


def _kp_conf(fila: Mapping[str, Any], indice: int) -> float | None:
    keypoints = fila.get("keypoints") or []
    if indice >= len(keypoints):
        return None
    keypoint = keypoints[indice]
    if keypoint is None or len(keypoint) < 3 or keypoint[2] is None:
        return None
    return float(keypoint[2])


def _punto(lado: Mapping[str, Any] | None, nombre: str) -> tuple[float, float] | None:
    if not lado:
        return None
    punto = lado.get(nombre)
    if punto is None or len(punto) < 2:
        return None
    return (float(punto[0]), float(punto[1]))


def _distancia(
    a: tuple[float, float] | None, b: tuple[float, float] | None
) -> float | None:
    if a is None or b is None:
        return None
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def caracteristicas_calidad_pose(
    filas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Familia (a): confianza de keypoints de la cadena y de la detección."""
    confianzas: list[float] = []
    minimos_por_frame: list[float] = []
    frames_incompletos = 0
    for fila in filas:
        valores_frame: list[float] = []
        incompleto = False
        for indice in CADENA_KP:
            confianza = _kp_conf(fila, indice)
            if confianza is None or confianza <= 0.0:
                incompleto = True
                continue
            valores_frame.append(confianza)
            confianzas.append(confianza)
        if incompleto:
            frames_incompletos += 1
        if valores_frame:
            minimos_por_frame.append(min(valores_frame))
    detecciones = [
        float(fila["confidence"])
        for fila in filas
        if fila.get("confidence") is not None
    ]
    n = len(filas)
    return {
        "kp_cadena_mean": statistics.mean(confianzas) if confianzas else None,
        "kp_cadena_p10": percentil(confianzas, 10),
        "kp_cadena_min": min(confianzas) if confianzas else None,
        "kp_cadena_fraccion_bajo_0_5": fraccion_bajo(confianzas, UMBRAL_KP_BAJA),
        "kp_frame_min_mediana": (
            statistics.median(minimos_por_frame) if minimos_por_frame else None
        ),
        "kp_frames_cadena_incompleta": (
            frames_incompletos / n if n else None
        ),
        "det_conf_media": statistics.mean(detecciones) if detecciones else None,
        "det_conf_min": min(detecciones) if detecciones else None,
        "det_conf_max": max(detecciones) if detecciones else None,
        "det_conf_rango": (
            max(detecciones) - min(detecciones) if detecciones else None
        ),
    }


def caracteristicas_anatomia(
    filas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Familia (b): estabilidad anatómica (CV de segmentos, asimetría, huecos)."""
    torso_izq: list[float | None] = []
    torso_der: list[float | None] = []
    segmentos: dict[str, list[float]] = {
        "cadera_rodilla_izq": [],
        "cadera_rodilla_der": [],
        "rodilla_tobillo_izq": [],
        "rodilla_tobillo_der": [],
    }
    frames_incompletos = 0
    for fila in filas:
        geometria = fila.get("geometry") or {}
        izquierda = geometria.get("left")
        derecha = geometria.get("right")
        t_izq = izquierda.get("torso_length_px") if izquierda else None
        t_der = derecha.get("torso_length_px") if derecha else None
        torso_izq.append(float(t_izq) if t_izq is not None else None)
        torso_der.append(float(t_der) if t_der is not None else None)
        incompleto = False
        for nombre, lado in (("izq", izquierda), ("der", derecha)):
            hombro = _punto(lado, "shoulder")
            cadera = _punto(lado, "hip")
            rodilla = _punto(lado, "knee")
            tobillo = _punto(lado, "ankle")
            if None in (hombro, cadera, rodilla, tobillo):
                incompleto = True
            cadera_rodilla = _distancia(cadera, rodilla)
            rodilla_tobillo = _distancia(rodilla, tobillo)
            if cadera_rodilla is not None:
                segmentos[f"cadera_rodilla_{nombre}"].append(cadera_rodilla)
            if rodilla_tobillo is not None:
                segmentos[f"rodilla_tobillo_{nombre}"].append(rodilla_tobillo)
        if incompleto:
            frames_incompletos += 1
    n = len(filas)
    return {
        "cv_torso_izq": cv(torso_izq),
        "cv_torso_der": cv(torso_der),
        "ratio_torso_mediana": ratio_mediana_pares(torso_izq, torso_der),
        "cv_cadera_rodilla_izq": cv(segmentos["cadera_rodilla_izq"]),
        "cv_cadera_rodilla_der": cv(segmentos["cadera_rodilla_der"]),
        "cv_rodilla_tobillo_izq": cv(segmentos["rodilla_tobillo_izq"]),
        "cv_rodilla_tobillo_der": cv(segmentos["rodilla_tobillo_der"]),
        "fraccion_frames_geometria_incompleta": (
            frames_incompletos / n if n else None
        ),
    }


def caracteristicas_persistencia(
    filas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Familia (c): persistencia y continuidad del track."""
    ordenadas = sorted(filas, key=lambda f: int(f["frame_position"]))
    if not ordenadas:
        return {
            "hits_max": None,
            "duracion_s": None,
            "fraccion_huecos": None,
            "longest_static_frames": None,
            "longest_static_fraction": None,
            "longest_static_span_s": None,
        }
    estatico = longest_static_stretch(ordenadas)
    n = len(ordenadas)
    primera = int(ordenadas[0]["frame_position"])
    ultima = int(ordenadas[-1]["frame_position"])
    span = ultima - primera + 1
    duracion_ns = int(ordenadas[-1]["timestamp_ns"]) - int(
        ordenadas[0]["timestamp_ns"]
    )
    if estatico["start_index"] is not None:
        span_estatico_ns = int(
            ordenadas[estatico["end_index"]]["timestamp_ns"]
        ) - int(ordenadas[estatico["start_index"]]["timestamp_ns"])
    else:
        span_estatico_ns = None
    return {
        "hits_max": max(int(f.get("hits") or 0) for f in ordenadas),
        "duracion_s": duracion_ns / 1e9,
        "fraccion_huecos": (span - n) / span if span > 0 else None,
        "longest_static_frames": estatico["frames"],
        "longest_static_fraction": estatico["frames"] / n if n else None,
        "longest_static_span_s": (
            span_estatico_ns / 1e9 if span_estatico_ns is not None else None
        ),
    }


def caracteristicas_nuevas(
    filas: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Las tres familias nuevas predeclaradas, por track."""
    return {
        **caracteristicas_calidad_pose(filas),
        **caracteristicas_anatomia(filas),
        **caracteristicas_persistencia(filas),
    }


# ---------------------------------------------------------------------------
# Payload O3
# ---------------------------------------------------------------------------


def cargar_payload_o3(ruta: str | Path = O3_PAYLOAD) -> dict[str, Any]:
    with Path(ruta).open(encoding="utf-8") as origen:
        return json.load(origen)


def combo_congelado(payload: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Umbrales verbatim del combo publicado en O3 (forma de un lado)."""
    rangos = payload["separabilidad"]["combinacion_descriptiva"]["rangos_fantasma"]
    return {
        "longest_static_fraction": {
            "min": float(rangos["longest_static_fraction"]["min"])
        },
        "estab_standing_fraction": {
            "min": float(rangos["estab_standing_fraction"]["min"])
        },
        "path_before_longest_static_px": {
            "max": float(rangos["path_before_longest_static_px"]["max"])
        },
    }


def grupos_desde_payload(
    payload: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Referencias (event_id, track_id) por grupo publicado en O3."""
    grupos: dict[str, list[dict[str, Any]]] = {
        "fantasma_conocido": [],
        "primario_confirmante_caida_estatica": [],
        "secundario_muestra_multideteccion": [],
    }
    for evento in payload["eventos"]:
        for track in evento["tracks"]:
            presente = track.get("grupos") or []
            referencia = {
                "event_id": str(evento["event_id"]),
                "track_id": int(track["track_id"]),
                "dataset": track.get("dataset"),
            }
            for grupo in grupos:
                if grupo in presente:
                    grupos[grupo].append(referencia)
    esperado = {
        "fantasma_conocido": 3,
        "primario_confirmante_caida_estatica": 23,
        "secundario_muestra_multideteccion": 77,
    }
    for grupo, n in esperado.items():
        if len(grupos[grupo]) != n:
            raise ValueError(
                f"grupo {grupo}: esperados {n} tracks del payload O3, "
                f"encontrados {len(grupos[grupo])}"
            )
    return grupos


def _parsear_referencia(texto: str) -> tuple[str, int]:
    evento, _, track = texto.rpartition("#track=")
    if not evento or not track:
        raise ValueError(f"referencia de track inválida en payload O3: {texto!r}")
    return evento, int(track)


def sin_etiquetar_en_combo(payload: Mapping[str, Any]) -> set[tuple[str, int]]:
    """Los secundarios sin etiquetar dentro del combo O3 (abstención)."""
    descripcion = payload["separabilidad"]["combinacion_descriptiva"]
    return {_parsear_referencia(texto) for texto in descripcion["contraejemplos_secundarios"]}


# ---------------------------------------------------------------------------
# Streaming de la caché con el visor actual
# ---------------------------------------------------------------------------


def indice_cache(
    cache_root: str | Path, cache_id: str, split: str
) -> dict[str, Path]:
    cache_dir = Path(cache_root) / cache_id / split
    return {ruta.stem: ruta for ruta in sorted(cache_dir.rglob("*.jsonl"))}


def _cabecera_cache(ruta: Path) -> dict[str, Any]:
    with ruta.open(encoding="utf-8") as origen:
        return json.loads(origen.readline())


def trazar_evento_desde_cache(
    ruta: Path, cache_id: str, split: str
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Traza un evento con el visor actual (``crear_motor_prueba`` vía glue)."""
    from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
    from trazar_cache_tracks import trazar_evento  # noqa: E402

    header, frames = _read_event_cache(ruta, cache_id=cache_id, split=split)
    track_rows: list[dict[str, Any]] = []
    for record in trazar_evento(header, frames):
        if record["record_kind"] == "track":
            track_rows.append(record)
    return header, frames, track_rows


def _agrupar_por_track(
    track_rows: Sequence[Mapping[str, Any]],
) -> dict[int, list[Mapping[str, Any]]]:
    por_track: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in track_rows:
        por_track[int(fila["track_id"])].append(fila)
    return dict(por_track)


def caracteristicas_por_track(
    por_track: Mapping[int, Sequence[Mapping[str, Any]]],
    n_frames_evento: int,
) -> dict[int, dict[str, Any]]:
    resultado: dict[int, dict[str, Any]] = {}
    for track_id, filas in por_track.items():
        resultado[int(track_id)] = {
            "o3": caracteristicas_track(filas, n_frames_evento=n_frames_evento),
            "nuevos": caracteristicas_nuevas(filas),
        }
    return resultado


# ---------------------------------------------------------------------------
# Reproducción O3 y agregados
# ---------------------------------------------------------------------------


def _iguales(a: Any, b: Any, tolerancia: float = 1e-6) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        escala = max(1.0, abs(float(a)), abs(float(b)))
        return abs(float(a) - float(b)) <= tolerancia * escala
    return a == b


def comparar_reproduccion(
    payload: Mapping[str, Any],
    trazas: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Compara las features O3 recomputadas hoy contra las almacenadas en O3."""
    campos = {
        campo: {"n_comparados": 0, "n_distintos": 0, "max_abs_diff": None}
        for campo in CAMPOS_REPRODUCCION
    }
    n_tracks_o3 = 0
    n_ausentes = 0
    n_actuales = sum(len(t["tracks"]) for t in trazas.values())
    for evento in payload["eventos"]:
        event_id = str(evento["event_id"])
        traza = trazas.get(event_id)
        for track in evento["tracks"]:
            n_tracks_o3 += 1
            track_id = int(track["track_id"])
            actual = traza["tracks"].get(track_id) if traza else None
            if actual is None:
                n_ausentes += 1
                continue
            for campo in CAMPOS_REPRODUCCION:
                almacenado = track.get(campo)
                recomputado = actual["o3"].get(campo)
                entrada = campos[campo]
                entrada["n_comparados"] += 1
                if not _iguales(almacenado, recomputado):
                    entrada["n_distintos"] += 1
                if (
                    almacenado is not None
                    and recomputado is not None
                    and isinstance(almacenado, (int, float))
                    and isinstance(recomputado, (int, float))
                ):
                    diferencia = abs(float(almacenado) - float(recomputado))
                    if (
                        entrada["max_abs_diff"] is None
                        or diferencia > entrada["max_abs_diff"]
                    ):
                        entrada["max_abs_diff"] = diferencia
    return {
        "n_tracks_o3": n_tracks_o3,
        "n_tracks_actuales_en_eventos_involucrados": n_actuales,
        "n_tracks_o3_ausentes_en_traza_actual": n_ausentes,
        "n_tracks_actuales_extra": max(0, n_actuales - (n_tracks_o3 - n_ausentes)),
        "tolerancia": "1e-6 absoluta + 1e-6 relativa (None solo igual a None)",
        "campos": campos,
        "todos_los_campos_iguales": all(
            entrada["n_distintos"] == 0 for entrada in campos.values()
        ),
    }


def _resumen_o3(feats: Mapping[str, Any]) -> dict[str, Any]:
    return {campo: feats.get(campo) for campo in CAMPOS_O3_REGISTRO}


def _features_planos(registro: Mapping[str, Any]) -> dict[str, Any]:
    planos = {campo: (registro.get("o3") or {}).get(campo) for campo in CAMPOS_O3_COMPARADOS}
    planos.update(
        {campo: (registro.get("nuevos") or {}).get(campo) for campo in CAMPOS_NUEVOS_COMPARADOS}
    )
    return planos


# ---------------------------------------------------------------------------
# Reglas candidatas (descriptivas, congeladas antes de medir)
# ---------------------------------------------------------------------------


def _entre(valor: Any, bajo: float, alto: float) -> bool:
    return valor is not None and bajo <= float(valor) <= alto


def _menor_igual(valor: Any, umbral: float) -> bool:
    return valor is not None and float(valor) <= umbral


def _mayor_igual(valor: Any, umbral: float) -> bool:
    return valor is not None and float(valor) >= umbral


def reglas_candidatas(
    combo: Mapping[str, Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Reglas candidatas descriptivas con umbrales redondos predeclarados.

    Ninguna se implementa: la tabla de decisión solo informa si pasarían la
    barra. Los umbrales no se ajustan después de ver las mediciones nuevas.
    """

    def combo_dentro(feats: Mapping[str, Any]) -> bool:
        return bool(evaluar_combo(feats, combo)["dentro"])

    return [
        {
            "nombre": "combo_o3_congelado",
            "descripcion": (
                "Combo descriptivo de O3 congelado (fracción estática ≥ mínimo, "
                "STANDING ≥ mínimo, camino previo ≤ máximo del payload)."
            ),
            "predicado": combo_dentro,
        },
        {
            "nombre": "det_conf_baja",
            "descripcion": (
                "det_conf_mean ≤ 0,5. En O3 los fantasmas daban 0,32-0,44 y los "
                "primarios caídos ≥ 0,77; 0,5 es el punto medio redondo de la "
                "escala 0-1 y no depende de las medidas nuevas."
            ),
            "predicado": lambda f: _menor_igual(f.get("det_conf_mean"), 0.5),
        },
        {
            "nombre": "pocos_hits",
            "descripcion": (
                "hits_max ≤ 30. En O3 los fantasmas daban 7-27 y los primarios "
                "caídos ≥ 38; 30 es un umbral redondo entre ambos."
            ),
            "predicado": lambda f: _menor_igual(f.get("hits_max"), 30),
        },
        {
            "nombre": "torso_estable",
            "descripcion": (
                "max(cv_torso_izq, cv_torso_der) ≤ 0,10 (CV = pstdev/media): "
                "estabilidad anatómica del torso al 10 %."
            ),
            "predicado": lambda f: (
                f.get("cv_torso_izq") is not None
                and f.get("cv_torso_der") is not None
                and max(f["cv_torso_izq"], f["cv_torso_der"]) <= 0.10
            ),
        },
        {
            "nombre": "ratio_torso_plausible",
            "descripcion": (
                "ratio_torso_mediana en [0,5, 2,0]: simetría izquierda/derecha "
                "dentro de un factor 2 (plausibilidad anatómica)."
            ),
            "predicado": lambda f: _entre(f.get("ratio_torso_mediana"), 0.5, 2.0),
        },
        {
            "nombre": "huecos_altos",
            "descripcion": (
                "fraccion_huecos ≥ 0,5: más frames ausentes que presentes dentro "
                "del span del track (continuidad intermitente)."
            ),
            "predicado": lambda f: _mayor_igual(f.get("fraccion_huecos"), 0.5),
        },
        {
            "nombre": "combo_y_det_conf",
            "descripcion": "combo O3 congelado AND det_conf_mean ≤ 0,5.",
            "predicado": lambda f: combo_dentro(f)
            and _menor_igual(f.get("det_conf_mean"), 0.5),
        },
    ]


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------


def main() -> int:
    payload = cargar_payload_o3()
    cache_id = str(payload.get("cache_definitiva_id") or CACHE_DEFINITIVA_ID)
    combo = combo_congelado(payload)
    grupos = grupos_desde_payload(payload)
    fantasmas_definidos = {
        (str(evento), int(track))
        for evento, tracks in payload["definiciones"][
            "fantasmas_conocidos_manuales"
        ].items()
        for track in tracks
    }
    fantasmas_grupo = {
        (ref["event_id"], ref["track_id"])
        for ref in grupos["fantasma_conocido"]
    }
    if fantasmas_definidos != fantasmas_grupo:
        raise ValueError(
            "los fantasmas de definiciones y de grupos no coinciden: "
            f"{sorted(fantasmas_definidos)} != {sorted(fantasmas_grupo)}"
        )
    sin_etiquetar_ref = sin_etiquetar_en_combo(payload)
    indice = indice_cache(CACHE_ROOT, cache_id, SPLIT)

    limitaciones: list[str] = []

    # 1. Trazas de los eventos involucrados (fantasmas + controles O3).
    eventos_involucrados = sorted(
        {ref["event_id"] for refs in grupos.values() for ref in refs}
    )
    trazas: dict[str, dict[str, Any]] = {}
    for numero, event_id in enumerate(eventos_involucrados, start=1):
        ruta = indice.get(event_id)
        if ruta is None:
            limitaciones.append(
                f"evento {event_id} ausente de la caché {cache_id}/{SPLIT}"
            )
            continue
        _header, frames, track_rows = trazar_evento_desde_cache(
            ruta, cache_id, SPLIT
        )
        por_track = _agrupar_por_track(track_rows)
        trazas[event_id] = {
            "n_frames": len(frames),
            "tracks": caracteristicas_por_track(por_track, len(frames)),
        }
        print(
            f"[evento {numero}/{len(eventos_involucrados)}] {event_id} "
            f"frames={len(frames)} tracks={len(por_track)}",
            flush=True,
        )

    # 2. Reproducción O3 con el visor actual.
    reproduccion = comparar_reproduccion(payload, trazas)

    # 3. Registros por track de los grupos publicados.
    registros: list[dict[str, Any]] = []
    for grupo, referencias in grupos.items():
        for referencia in referencias:
            traza = trazas.get(referencia["event_id"])
            features = (
                traza["tracks"].get(referencia["track_id"]) if traza else None
            )
            clave = (referencia["event_id"], referencia["track_id"])
            registros.append(
                {
                    "event_id": referencia["event_id"],
                    "track_id": referencia["track_id"],
                    "dataset": referencia["dataset"],
                    "grupo": grupo,
                    "sin_etiquetar_en_combo_o3": clave in sin_etiquetar_ref,
                    "presente_en_traza_actual": features is not None,
                    "o3": _resumen_o3(features["o3"]) if features else None,
                    "nuevos": features["nuevos"] if features else None,
                    "combo_o3": (
                        evaluar_combo(features["o3"], combo)
                        if features
                        else None
                    ),
                }
            )
    n_ausentes_grupos = sum(
        1 for registro in registros if not registro["presente_en_traza_actual"]
    )
    if n_ausentes_grupos:
        limitaciones.append(
            f"{n_ausentes_grupos} tracks de grupos O3 no existen con el mismo "
            "track_id en la traza actual: quedan fuera de los denominadores del combo"
        )

    # 4. Controles inmóviles reales desde not_fallen (regla predeclarada).
    not_fallen = sorted(
        event_id
        for event_id, ruta in indice.items()
        if str(_cabecera_cache(ruta).get("label") or "") == "not_fallen"
    )
    resumenes_inmoviles: list[dict[str, Any]] = []
    n_evaluados = 0
    n_sin_track = 0
    n_cumplen = 0
    for event_id in not_fallen:
        if n_cumplen >= INMOVIL_MAX_EVENTOS:
            break
        n_evaluados += 1
        ruta = indice[event_id]
        header, frames, track_rows = trazar_evento_desde_cache(
            ruta, cache_id, SPLIT
        )
        por_track = _agrupar_por_track(track_rows)
        principal = track_principal(por_track)
        if principal is None:
            n_sin_track += 1
            continue
        features = caracteristicas_por_track(por_track, len(frames))[principal]
        resumen = {
            "event_id": event_id,
            "dataset": header.get("dataset"),
            "track_id": principal,
            "n_frames_evento": len(frames),
            "n_tracks_evento": len(por_track),
            "longest_static_span_ns": features["o3"].get(
                "longest_static_span_ns"
            ),
            "estab_standing_fraction": features["o3"].get(
                "estab_standing_fraction"
            ),
            "o3": _resumen_o3(features["o3"]),
            "nuevos": features["nuevos"],
        }
        resumenes_inmoviles.append(resumen)
        if cumple_regla_inmovil(resumen):
            n_cumplen += 1
            print(
                f"[inmóvil {n_cumplen}] {event_id} "
                f"track={principal} static_s="
                f"{(features['o3'].get('longest_static_span_ns') or 0) / 1e9:.1f} "
                f"standing={features['o3'].get('estab_standing_fraction')}",
                flush=True,
            )
    inmuebles = seleccionar_inmoviles(resumenes_inmoviles)
    embudo_inmoviles = {
        "n_evaluados": n_evaluados,
        "n_con_track_principal": len(resumenes_inmoviles),
        "n_static_10s": sum(
            1
            for r in resumenes_inmoviles
            if r.get("longest_static_span_ns") is not None
            and int(r["longest_static_span_ns"]) >= INMOVIL_LONGEST_STATIC_NS
        ),
        "n_standing_0_8": sum(
            1
            for r in resumenes_inmoviles
            if r.get("estab_standing_fraction") is not None
            and float(r["estab_standing_fraction"])
            >= INMOVIL_STANDING_FRACTION
        ),
        "n_ambos_criterios": sum(
            1 for r in resumenes_inmoviles if cumple_regla_inmovil(r)
        ),
        "nota": (
            "embudo descriptivo sobre el track principal evaluado; la regla "
            "declarada exige ambos criterios y el orden por event_id fija el "
            "recorte"
        ),
    }
    if not inmuebles:
        limitaciones.append(
            "ningún evento not_fallen cumple la regla de inmovilidad: el "
            "control inmóvil real queda vacío y sus comparaciones son insufficient"
        )

    # 5. Features planas por grupo para rangos y comparaciones.
    features_por_grupo: dict[str, list[dict[str, Any]]] = {
        "fantasma": [],
        "primario_caido_quieto": [],
        "secundario_multi_sin_etiquetar": [],
        "inmueble_real": [],
    }
    for registro in registros:
        if not registro["presente_en_traza_actual"]:
            continue
        planos = _features_planos(registro)
        if registro["grupo"] == "fantasma_conocido":
            features_por_grupo["fantasma"].append(planos)
        elif registro["grupo"] == "primario_confirmante_caida_estatica":
            features_por_grupo["primario_caido_quieto"].append(planos)
        elif registro["grupo"] == "secundario_muestra_multideteccion":
            features_por_grupo["secundario_multi_sin_etiquetar"].append(planos)
    n_fantasmas_verificados = len(features_por_grupo["fantasma"])
    # Un fantasma no verificable no puede satisfacer ninguna regla: se
    # rellena con un registro vacío para mantener el denominador 3 de la barra.
    while len(features_por_grupo["fantasma"]) < 3:
        features_por_grupo["fantasma"].append({})
    if n_fantasmas_verificados < 3:
        limitaciones.append(
            f"{3 - n_fantasmas_verificados} fantasma(s) no verificable(s) en la "
            "traza actual: cuentan como no satisfactor de cualquier regla"
        )
    for inmueble in inmuebles:
        features_por_grupo["inmueble_real"].append(
            {
                **{
                    campo: inmueble["o3"].get(campo)
                    for campo in CAMPOS_O3_COMPARADOS
                },
                **{
                    campo: inmueble["nuevos"].get(campo)
                    for campo in CAMPOS_NUEVOS_COMPARADOS
                },
            }
        )

    rangos_por_grupo: dict[str, dict[str, Any]] = {}
    comparaciones: dict[str, dict[str, Any]] = {}
    for campo in CAMPOS_COMPARADOS:
        valores = {
            grupo: [features.get(campo) for features in lista]
            for grupo, lista in features_por_grupo.items()
        }
        rangos_por_grupo[campo] = {
            grupo: _resumen_valores(lista) for grupo, lista in valores.items()
        }
        comparaciones[campo] = {
            "vs_primario_caido_quieto": veredicto_solape(
                valores["fantasma"], valores["primario_caido_quieto"]
            ),
            "vs_inmueble_real": veredicto_solape(
                valores["fantasma"], valores["inmueble_real"]
            ),
            "vs_secundario_sin_etiquetar": veredicto_solape(
                valores["fantasma"], valores["secundario_multi_sin_etiquetar"]
            ),
        }

    # 6. Combo congelado sobre los grupos.
    def _dentro(grupo_registro: str) -> list[dict[str, Any]]:
        return [
            r
            for r in registros
            if r["grupo"] == grupo_registro and r["combo_o3"] is not None
        ]

    fantasmas_dentro = [
        r for r in _dentro("fantasma_conocido") if r["combo_o3"]["dentro"]
    ]
    primarios_dentro = [
        r
        for r in _dentro("primario_confirmante_caida_estatica")
        if r["combo_o3"]["dentro"]
    ]
    secundarios_dentro = [
        r
        for r in _dentro("secundario_muestra_multideteccion")
        if r["combo_o3"]["dentro"]
    ]
    secundarios_sin_etiquetar_dentro = [
        r for r in secundarios_dentro if r["sin_etiquetar_en_combo_o3"]
    ]
    # Comprobación de semántica: forma de un lado vs dos lados sobre lo
    # almacenado en O3 (no sobre lo recomputado; no refitea nada).
    rangos = payload["separabilidad"]["combinacion_descriptiva"]["rangos_fantasma"]

    def _dentro_dos_lados(track: Mapping[str, Any]) -> bool:
        ls = track.get("longest_static_fraction")
        st = track.get("estab_standing_fraction")
        pb = track.get("path_before_longest_static_px")
        if ls is None or st is None or pb is None:
            return False
        return (
            rangos["longest_static_fraction"]["min"] <= ls
            <= rangos["longest_static_fraction"]["max"]
            and rangos["estab_standing_fraction"]["min"] <= st
            <= rangos["estab_standing_fraction"]["max"]
            and rangos["path_before_longest_static_px"]["min"] <= pb
            <= rangos["path_before_longest_static_px"]["max"]
        )

    conteo_dos_lados = {"fantasma": 0, "primario": 0, "secundario": 0}
    for evento in payload["eventos"]:
        for track in evento["tracks"]:
            grupos_track = track.get("grupos") or []
            if not _dentro_dos_lados(track):
                continue
            if "fantasma_conocido" in grupos_track:
                conteo_dos_lados["fantasma"] += 1
            if "primario_confirmante_caida_estatica" in grupos_track:
                conteo_dos_lados["primario"] += 1
            if "secundario_muestra_multideteccion" in grupos_track:
                conteo_dos_lados["secundario"] += 1

    combo_resumen = {
        "umbrales": combo,
        "forma_publicada": (
            "longest_static_fraction ≥ min AND estab_standing_fraction ≥ min "
            "AND path_before_longest_static_px ≤ max"
        ),
        "fuente": (
            "separabilidad.combinacion_descriptiva.rangos_fantasma del payload "
            "O3; congelado, sin refitear"
        ),
        "n_fantasmas": len(_dentro("fantasma_conocido")),
        "n_fantasmas_dentro": len(fantasmas_dentro),
        "n_primarios_caidos": len(_dentro("primario_confirmante_caida_estatica")),
        "n_primarios_caidos_dentro": len(primarios_dentro),
        "n_secundarios": len(_dentro("secundario_muestra_multideteccion")),
        "n_secundarios_dentro": len(secundarios_dentro),
        "secundarios_sin_etiquetar_dentro": [
            f"{r['event_id']}#track={r['track_id']}"
            for r in secundarios_sin_etiquetar_dentro
        ],
        "n_secundarios_sin_etiquetar_dentro": len(
            secundarios_sin_etiquetar_dentro
        ),
        "comprobacion_dos_lados_sobre_almacenado_o3": conteo_dos_lados,
        "nota_dos_lados": (
            "los rangos se publicaron verbatim; la forma publicada del combo es "
            "de un lado (≥, ≥, ≤). Sobre lo almacenado en O3 ambas formas dan "
            "los mismos conteos, así que la semántica no cambia el resultado."
        ),
    }

    # 7. Tabla de decisión descriptiva.
    reglas = reglas_candidatas(combo)
    grupos_decision = {
        "fantasma": features_por_grupo["fantasma"],
        "primario_caido_quieto": features_por_grupo["primario_caido_quieto"],
        "inmueble_real": features_por_grupo["inmueble_real"],
    }
    tabla_decision = [
        construir_fila_decision(
            regla,
            grupos_decision,
            features_por_grupo["secundario_multi_sin_etiquetar"],
        )
        for regla in reglas
    ]
    reglas_con_barra = [
        fila["regla"]
        for fila in tabla_decision
        if fila["pasa_bar_etiquetados"]
    ]
    reglas_pasa_estricto = [
        fila["regla"] for fila in tabla_decision if fila["pasa_bar_estricto"]
    ]

    # 8. Salida.
    salida = {
        "schema_version": 1,
        "tarea": (
            "S30-F0 diagnóstico de separabilidad de fantasmas (sin filtros, "
            "sin cambios en src/, sin commits)"
        ),
        "fuente_o3": str(O3_PAYLOAD.relative_to(ROOT)),
        "cache_definitiva_id": cache_id,
        "split": SPLIT,
        "metadata": {
            "objetivo": (
                "Examinar si los 3 fantasmas conocidos son separables de "
                "personas reales quietas/inmóviles por calidad de pose, "
                "anatomía, persistencia y continuidad, con el combo O3 "
                "congelado y familias nuevas predeclaradas."
            ),
            "fabrica_motor": (
                "crear_motor_prueba (configs/visor_prueba.json, visor actual = "
                "C2 de hoy) vía trazar_evento de "
                "experiments/s25_motor/trazar_cache_tracks.py"
            ),
            "diferencia_temporal_visor": (
                "O3 se midió en S25 con el visor de entonces; hoy incluye los "
                "cambios de S26-S29. La sección reproduccion_o3 compara las "
                "features O3 recomputadas contra las almacenadas para "
                "cuantificar la diferencia."
            ),
            "definiciones": {
                "radio_estatico_px": RADIO_ESTATICO_PX,
                "longest_static_stretch": (
                    "Run maximal de filas presentes con frame_position "
                    "consecutivos (la ausencia rompe el run) y rango de centro "
                    "≤15 px en x e y. Definición O3 reutilizada por import."
                ),
                "combo_congelado": (
                    "Se evalúa tal como se publicó en O3 (rangos verbatim); no "
                    "se refitea sobre n=3."
                ),
                "cv": (
                    "pstdev/media sobre valores presentes; None si n<2 o "
                    "media ≤ 0."
                ),
                "percentil": "interpolación lineal sobre valores ordenados.",
                "fraccion_bajo": (
                    "proporción estrictamente menor que el umbral; los None se "
                    "ignoran."
                ),
                "ratio_torso_mediana": (
                    "mediana por frame de torso_izq/torso_der cuando ambos "
                    "existen y el derecho es >0."
                ),
                "veredicto_solape": (
                    "insufficient si un grupo no tiene valores; overlaps si los "
                    "rangos se cortan; disjoint-with-margin si están "
                    "estrictamente separados. El gap relativo se reporta "
                    "aparte y no invierte el veredicto."
                ),
                "regla_inmoviles": {
                    "fuente": (
                        "eventos con label not_fallen de la caché definitiva "
                        "(split train)"
                    ),
                    "track": (
                        "track principal del evento (más filas presentes; "
                        "desempate por menor track_id)"
                    ),
                    "criterio": (
                        "longest_static_span_ns ≥ 10 s AND "
                        "estab_standing_fraction ≥ 0,8"
                    ),
                    "orden_y_limite": (
                        "eventos en orden lexicográfico de event_id; se "
                        "conservan los primeros 60 que cumplen"
                    ),
                    "declarada_antes_de_medir": True,
                    "justificacion": (
                        "10 s de permanencia espacial (centro de bbox ≤15 px) y "
                        "0,8 de postura STANDING estabilizada identifican a una "
                        "persona real quieta de pie sin etiquetado manual."
                    ),
                },
                "barra_decision": (
                    "Pasa la barra si los 3 fantasmas satisfacen la regla y "
                    "ningún control etiquetado (primarios caídos-quietos + "
                    "inmóviles reales) la satisface. Los secundarios sin "
                    "etiquetar son abstención: nunca TP ni FP; si alguno la "
                    "satisface, el estado es abstencion_sin_etiquetar y la "
                    "barra estricta no pasa."
                ),
            },
            "familias_nuevas": {
                "calidad_pose": (
                    "confianza de keypoints de la cadena (hombros, caderas, "
                    "rodillas, tobillos): media, p10, mínimo, fracción <0,5, "
                    "mínimo por frame (mediana) y frames con cadena incompleta; "
                    "confianza de detección: media, mínimo, máximo y rango."
                ),
                "anatomia": (
                    "CV del torso por lado, mediana del ratio izquierda/derecha, "
                    "CV de cadera-rodilla y rodilla-tobillo por lado, y fracción "
                    "de frames con algún punto de la cadena ausente en la "
                    "geometría."
                ),
                "persistencia": (
                    "hits, duración, fracción de huecos dentro del span y "
                    "longest static stretch (definición O3)."
                ),
            },
            "reglas_candidatas": [
                {"nombre": r["nombre"], "descripcion": r["descripcion"]}
                for r in reglas
            ],
        },
        "seleccion": {
            "grupos_o3": {
                grupo: len(referencias) for grupo, referencias in grupos.items()
            },
            "sin_etiquetar_en_combo_o3": [
                f"{evento}#track={track}"
                for evento, track in sorted(sin_etiquetar_ref)
            ],
            "inmoviles": {
                "regla": (
                    "track principal de eventos not_fallen con "
                    "longest_static_span_ns ≥ 10 s y estab_standing_fraction "
                    "≥ 0,8; orden por event_id, máximo 60"
                ),
                "n_eventos_not_fallen_cache": len(not_fallen),
                "n_evaluados_hasta_el_limite": n_evaluados,
                "n_sin_track": n_sin_track,
                "n_seleccionados": len(inmuebles),
                "embudo": embudo_inmoviles,
                "eventos": [
                    {
                        "event_id": inmueble["event_id"],
                        "dataset": inmueble["dataset"],
                        "track_id": inmueble["track_id"],
                        "longest_static_span_s": (
                            float(inmueble["longest_static_span_ns"]) / 1e9
                            if inmueble["longest_static_span_ns"] is not None
                            else None
                        ),
                        "estab_standing_fraction": inmueble[
                            "estab_standing_fraction"
                        ],
                    }
                    for inmueble in inmuebles
                ],
            },
        },
        "reproduccion_o3": reproduccion,
        "tracks": registros,
        "rangos_por_grupo": rangos_por_grupo,
        "comparaciones_por_feature": comparaciones,
        "combo_o3_congelado": combo_resumen,
        "tabla_decision": tabla_decision,
        "resumen_decision": {
            "reglas_con_barra_etiquetados": reglas_con_barra,
            "reglas_con_barra_estricta": reglas_pasa_estricto,
            "descripcion": (
                "Descriptivo: ninguna regla se implementa. La barra estricta "
                "exige además cero secundarios sin etiquetar dentro."
            ),
        },
        "limitaciones": limitaciones
        + [
            "Solo 3 fantasmas conocidos (2 eventos): cualquier rango observado "
            "es frágil y las reglas candidatas son hipótesis descriptivas.",
            "Los 77 secundarios multi no tienen etiqueta de persona/fantasma: "
            "son abstención, nunca TP ni FP.",
            "Los controles primarios caídos-quietos son una muestra sesgada "
            "hacia caídas largas ya quietas (proceden de TP de O2).",
            "La caché es de solo lectura y no se modificó; el split es train.",
            "El visor actual difiere del de O3 (S26-S29): ver reproduccion_o3.",
        ],
    }
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with SALIDA.open("w", encoding="utf-8") as destino:
        json.dump(salida, destino, ensure_ascii=False, indent=1)
    print(f"Escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
