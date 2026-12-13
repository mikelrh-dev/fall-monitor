"""S27/F5 paso 1: diagnóstico de márgenes geométricos de los FN A15/B6.

Reproduce en solo lectura la caché definitiva (train) evento a evento a
través del motor real del visor con la configuración C2
(``configs/visor_prueba.json``) reutilizando el glue de trazas de S25
(``trazar_evento``): la identidad de track, la postura y la geometría por
lado salen del motor, nunca de una asociación inventada aquí.

Para cada evento A (nunca LYING raw), B (LYING raw sin estabilizar) y
control TP se calculan, desde la geometría cruda de las filas de track:

* cobertura de features usables por lado (trunk/aspecto) y causas de
  ausencia (hombro/cadera ausentes, segmento nulo, aspecto no calculable);
* máximos de trunk por lado y de aspecto, márgenes frente a los umbrales
  C2 (25 grados y 0.8) y margen conjunto normalizado en el mejor frame;
* análisis de paso conjunto: frames donde el trunk pasa pero el aspecto
  falla, donde el aspecto pasa pero ningún trunk pasa, donde ambos pasan
  en frames/lados distintos sin coincidir y donde coinciden de verdad;
* para B, rachas raw LYING por track (máximo, histograma, huecos y su
  causa) comparadas con la confirmación real del estabilizador C2
  (125 ms desde ``configs/visor_prueba.json``; el default de dataclass de
  300 ms NO se usa).

La subcausa A1-A5 y B1-B3 se clasifica con una precedencia explícita
(documentada en el JSON de salida) y se agregan percentiles de márgenes
para justificar o refutar, con evidencia, las tres variantes autorizadas
de F5: puntuación continua, lado más fiable e histéresis. No implementa
ninguna variante ni toca ``src/``.

Ejecutar desde la raíz del repo (CPU, un hilo):
    python -B experiments/s27/diagnostico_margenes_s27.py
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

TRUNK_MIN_DEG = 25.0
ASPECT_MIN = 0.8
CONFIRMACION_ESTABILIZADOR_NS = 125_000_000
MAX_GAP_ESTABILIZADOR_NS = 750_000_000

SPLIT = "train"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
RUTA_DIAGNOSTICO_S26 = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "diagnostico_c2_s26.json"
)
RUTA_CONFIG_VISOR = ROOT / "configs" / "visor_prueba.json"
RUTA_SALIDA = (
    ROOT / "experiments" / "s27" / "salidas" / "diagnostico_margenes_s27.json"
)

GRUPO_A = "A_nunca_lying_raw"
GRUPO_B = "B_raw_sin_estabilizar"
GRUPO_TP = "TP_control"


# ---------------------------------------------------------------------------
# Helpers puros (testeados en tests/test_diagnostico_margenes_s27.py)
# ---------------------------------------------------------------------------


def margenes_geometricos(
    trunk_deg: float | None,
    aspect: float | None,
    *,
    trunk_min: float = TRUNK_MIN_DEG,
    aspect_min: float = ASPECT_MIN,
) -> dict[str, Any]:
    """Márgenes frente a los umbrales C2 y flags de paso (inclusivos).

    Un valor ausente devuelve ``None``: no se inventa un margen cuando la
    feature no existe.
    """
    trunk_margin = None if trunk_deg is None else trunk_deg - trunk_min
    aspect_margin = None if aspect is None else aspect - aspect_min
    return {
        "trunk_margin": trunk_margin,
        "aspect_margin": aspect_margin,
        "trunk_pasa": None if trunk_margin is None else trunk_margin >= 0,
        "aspect_pasa": None if aspect_margin is None else aspect_margin >= 0,
    }


def calcular_rachas_lying(
    filas: Sequence[Mapping[str, Any]],
    *,
    confirmacion_ns: int,
    max_gap_ns: int,
) -> dict[str, Any]:
    """Rachas LYING consecutivas de un track y huecos entre rachas.

    ``filas`` son posiciones de frame ordenables de un mismo track con
    ``frame_position``, ``timestamp_ns``, ``presente`` y ``raw_posture``.
    Una racha es un tramo de frames consecutivos presentes con postura raw
    LYING. Cada hueco entre rachas se clasifica por su causa real en el
    motor:

    * ``raw_unknown``: el track está presente con postura UNKNOWN (limpia
      el candidato del estabilizador);
    * ``raw_otra_postura``: presente con STANDING/SITTING (oscilación);
    * ``track_ausente_corto``: track ausente y hueco <= ``max_gap_ns`` (el
      candidato sobrevive y el elapsed sigue creciendo);
    * ``track_ausente_largo``: track ausente y hueco > ``max_gap_ns`` (el
      contexto expira y el candidato se pierde);
    * ``mixto``: mezcla de las causas anteriores.
    """
    ordenadas = sorted(filas, key=lambda fila: fila["frame_position"])
    runs: list[dict[str, Any]] = []
    for fila in ordenadas:
        if not fila["presente"] or fila["raw_posture"] != "LYING":
            continue
        if runs and runs[-1]["fin_pos"] == fila["frame_position"] - 1:
            run = runs[-1]
            run["fin_pos"] = fila["frame_position"]
            run["fin_ts"] = fila["timestamp_ns"]
            run["n_frames"] += 1
        else:
            runs.append(
                {
                    "inicio_pos": fila["frame_position"],
                    "fin_pos": fila["frame_position"],
                    "inicio_ts": fila["timestamp_ns"],
                    "fin_ts": fila["timestamp_ns"],
                    "n_frames": 1,
                    "duracion_ns": 0,
                }
            )
    for run in runs:
        run["duracion_ns"] = run["fin_ts"] - run["inicio_ts"]

    por_posicion = {fila["frame_position"]: fila for fila in ordenadas}
    gaps: list[dict[str, Any]] = []
    for anterior, siguiente in zip(runs, runs[1:]):
        n_ausente = 0
        n_unknown = 0
        n_otra = 0
        for posicion in range(anterior["fin_pos"] + 1, siguiente["inicio_pos"]):
            fila = por_posicion.get(posicion)
            if fila is None or not fila["presente"]:
                n_ausente += 1
            elif fila["raw_posture"] == "UNKNOWN":
                n_unknown += 1
            else:
                n_otra += 1
        gap_ns = siguiente["inicio_ts"] - anterior["fin_ts"]
        if n_unknown and not n_ausente and not n_otra:
            causa = "raw_unknown"
        elif n_otra and not n_ausente and not n_unknown:
            causa = "raw_otra_postura"
        elif n_ausente and not n_unknown and not n_otra:
            causa = (
                "track_ausente_corto"
                if gap_ns <= max_gap_ns
                else "track_ausente_largo"
            )
        else:
            causa = "mixto"
        gaps.append(
            {
                "n_frames": siguiente["inicio_pos"] - anterior["fin_pos"] - 1,
                "n_frames_ausente": n_ausente,
                "n_frames_unknown": n_unknown,
                "n_frames_otra_postura": n_otra,
                "gap_ns": gap_ns,
                "causa": causa,
            }
        )

    duraciones = [run["duracion_ns"] for run in runs]
    maximos_frames = [run["n_frames"] for run in runs]
    hueco_confirma = any(
        gap["causa"] == "track_ausente_corto"
        and (siguiente["fin_ts"] - anterior["inicio_ts"]) >= confirmacion_ns
        for anterior, siguiente, gap in zip(runs, runs[1:], gaps)
    )
    return {
        "n_runs": len(runs),
        "runs": runs,
        "max_run_frames": max(maximos_frames, default=0),
        "max_run_ns": max(duraciones, default=0),
        "histograma_frames": dict(
            sorted(Counter(maximos_frames).items())
        ),
        "total_frames_lying": sum(maximos_frames),
        "gaps": gaps,
        "hay_hueco_rompe_candidato": any(
            gap["causa"] in ("raw_unknown", "track_ausente_largo", "mixto")
            for gap in gaps
        ),
        "hay_hueco_track_ausente_corto": any(
            gap["causa"] == "track_ausente_corto" for gap in gaps
        ),
        "hay_oscilacion_postura": any(
            gap["causa"] == "raw_otra_postura" for gap in gaps
        ),
        "alguna_racha_por_si_sola": max(duraciones, default=0)
        >= confirmacion_ns,
        "alguna_racha_con_hueco_que_confirmaria": hueco_confirma,
    }


def clasificar_subcausa_a(resumen: Mapping[str, Any]) -> str:
    """Subcausa A con precedencia explícita (A5 > A3 > A1 > A2 > A4).

    El residuo ``A4_conflicto_lados`` solo puede aparecer si existe un
    frame+lado con trunk y aspecto en paso conjunto y aun así no hubo
    LYING raw (lados en conflicto); se contabiliza aparte para no
    disfrazarlo de A4.
    """
    if resumen["n_frames_usables"] <= 0:
        return "A5"
    if not resumen["trunk_pasa"] and not resumen["aspect_pasa"]:
        return "A3"
    if resumen["aspect_pasa"] and not resumen["trunk_pasa"]:
        return "A1"
    if resumen["trunk_pasa"] and not resumen["aspect_pasa"]:
        return "A2"
    if not resumen["joint_pasa_mismo_lado_frame"]:
        return "A4"
    return "A4_conflicto_lados"


def clasificar_subcausa_b(resumen: Mapping[str, Any]) -> str:
    """Subcausa B con precedencia explícita (B0 > B3 > B1 > B2).

    ``B0_racha_suficiente_sin_estabilizar`` es un residuo de anomalía: una
    racha que por sí sola alcanza la confirmación configurada y aun así no
    estabilizó. B3 exige huecos que rompen el candidato (UNKNOWN, track
    ausente largo o mixto) o un hueco de track ausente corto; B1 es
    fragmentación multi-racha sin esos huecos (varias rachas, cada una más
    corta que la confirmación; puede ser en tracks distintos y no implica
    alternancia temporal en el mismo track); B2 cubre racha única o pocas.
    """
    if resumen["max_run_ns"] >= resumen["confirmacion_ns"]:
        return "B0_racha_suficiente_sin_estabilizar"
    if resumen["n_runs"] >= 2 and (
        resumen["hay_hueco_rompe_candidato"]
        or resumen["hay_hueco_track_ausente_corto"]
    ):
        return "B3"
    if resumen["n_runs"] >= 2:
        return "B1"
    return "B2"


# ---------------------------------------------------------------------------
# Utilidades numéricas
# ---------------------------------------------------------------------------


def _percentil(valores: Sequence[float], p: float) -> float | None:
    ordenados = sorted(valores)
    if not ordenados:
        return None
    if len(ordenados) == 1:
        return ordenados[0]
    posicion = (len(ordenados) - 1) * p / 100.0
    inferior = math.floor(posicion)
    superior = math.ceil(posicion)
    if inferior == superior:
        return ordenados[inferior]
    peso = posicion - inferior
    return ordenados[inferior] * (1.0 - peso) + ordenados[superior] * peso


def _resumen_percentiles(valores: Iterable[float | None]) -> dict[str, Any]:
    limpios = [valor for valor in valores if valor is not None]
    if not limpios:
        return {"n": 0}
    return {
        "n": len(limpios),
        "min": round(min(limpios), 4),
        "p25": round(_percentil(limpios, 25), 4),
        "mediana": round(_percentil(limpios, 50), 4),
        "p75": round(_percentil(limpios, 75), 4),
        "max": round(max(limpios), 4),
    }


def _redondear(valor: float | None, decimales: int = 4) -> float | None:
    return None if valor is None else round(valor, decimales)


# ---------------------------------------------------------------------------
# Streaming de la caché definitiva
# ---------------------------------------------------------------------------


def _causa_lado_ausente(lado: Mapping[str, Any]) -> str | None:
    """Por qué falta el trunk de un lado, a partir de sus puntos."""
    if lado["trunk_angle_deg"] is not None:
        return None
    if lado["shoulder"] is None and lado["hip"] is None:
        return "sin_hombro_ni_cadera"
    if lado["shoulder"] is None:
        return "sin_hombro"
    if lado["hip"] is None:
        return "sin_cadera"
    return "segmento_nulo"


def _rachas_por_track(
    track_rows: Sequence[Mapping[str, Any]],
    *,
    confirmacion_ns: int,
    max_gap_ns: int,
) -> dict[str, Any]:
    por_track: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in track_rows:
        por_track[fila["track_id"]].append(fila)

    tracks: list[dict[str, Any]] = []
    n_runs = 0
    max_run_frames = 0
    max_run_ns = 0
    histograma: Counter[int] = Counter()
    total_lying = 0
    gaps_agregados: list[dict[str, Any]] = []
    hueco_rompe = False
    hueco_ausente_corto = False
    oscilacion = False
    hueco_confirma = False
    for track_id in sorted(por_track):
        filas_track = sorted(
            por_track[track_id], key=lambda fila: fila["frame_position"]
        )
        posiciones = {fila["frame_position"]: fila for fila in filas_track}
        primera = min(posiciones)
        ultima = max(posiciones)
        secuencia = []
        for posicion in range(primera, ultima + 1):
            fila = posiciones.get(posicion)
            if fila is None:
                secuencia.append(
                    {
                        "frame_position": posicion,
                        "timestamp_ns": None,
                        "presente": False,
                        "raw_posture": None,
                    }
                )
            else:
                secuencia.append(
                    {
                        "frame_position": posicion,
                        "timestamp_ns": fila["timestamp_ns"],
                        "presente": True,
                        "raw_posture": fila["raw_posture"],
                    }
                )
        rachas = calcular_rachas_lying(
            secuencia,
            confirmacion_ns=confirmacion_ns,
            max_gap_ns=max_gap_ns,
        )
        tracks.append(
            {
                "track_id": track_id,
                "fila_min": primera,
                "fila_max": ultima,
                "n_runs": rachas["n_runs"],
                "max_run_frames": rachas["max_run_frames"],
                "max_run_ns": rachas["max_run_ns"],
                "runs": rachas["runs"],
                "gaps": rachas["gaps"],
            }
        )
        n_runs += rachas["n_runs"]
        max_run_frames = max(max_run_frames, rachas["max_run_frames"])
        max_run_ns = max(max_run_ns, rachas["max_run_ns"])
        histograma.update(rachas["histograma_frames"])
        total_lying += rachas["total_frames_lying"]
        gaps_agregados.extend(rachas["gaps"])
        hueco_rompe = hueco_rompe or rachas["hay_hueco_rompe_candidato"]
        hueco_ausente_corto = (
            hueco_ausente_corto or rachas["hay_hueco_track_ausente_corto"]
        )
        oscilacion = oscilacion or rachas["hay_oscilacion_postura"]
        hueco_confirma = (
            hueco_confirma or rachas["alguna_racha_con_hueco_que_confirmaria"]
        )

    return {
        "n_tracks_con_lying": len([t for t in tracks if t["n_runs"]]),
        "n_runs": n_runs,
        "max_run_frames": max_run_frames,
        "max_run_ns": max_run_ns,
        "histograma_frames": dict(sorted(histograma.items())),
        "total_frames_lying": total_lying,
        "gaps": gaps_agregados,
        "n_gaps_por_causa": dict(
            sorted(Counter(gap["causa"] for gap in gaps_agregados).items())
        ),
        "hay_hueco_rompe_candidato": hueco_rompe,
        "hay_hueco_track_ausente_corto": hueco_ausente_corto,
        "hay_oscilacion_postura": oscilacion,
        "alguna_racha_con_hueco_que_confirmaria": hueco_confirma,
        "n_runs_que_alcanzan_confirmacion": sum(
            1
            for track in tracks
            for run in track["runs"]
            if run["duracion_ns"] >= confirmacion_ns
        ),
        "tracks": tracks,
    }


def _resumen_evento(
    event_id: str,
    grupo: str,
    causa_fn: str | None,
    header: Mapping[str, Any],
    frame_records: Sequence[Mapping[str, Any]],
    track_rows: Sequence[Mapping[str, Any]],
    *,
    confirmacion_ns: int,
    max_gap_ns: int,
    absent_rows: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    filas_por_frame: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in track_rows:
        filas_por_frame[fila["frame_position"]].append(fila)

    max_trunk: dict[str, float | None] = {"izquierdo": None, "derecho": None}
    max_aspecto: float | None = None
    filas_usables = 0
    causas: Counter[str] = Counter()
    lados_ausentes: dict[str, Counter[str]] = {
        "izquierdo": Counter(),
        "derecho": Counter(),
    }
    filas_con_trunk_lado: Counter[str] = Counter()
    frames_trunk_pasa_lado: Counter[str] = Counter()
    diferencias_lados: list[float] = []
    conflictos_lados: Counter[str] = Counter()
    mejor_frame_trunk: dict[str, Any] | None = None
    mejor_frame_aspecto: dict[str, Any] | None = None

    for fila in track_rows:
        geometria = fila["geometry"]
        aspecto = geometria["bbox_aspect_ratio"]
        lados = {"izquierdo": geometria["left"], "derecho": geometria["right"]}
        trunk = {
            nombre: lado["trunk_angle_deg"] for nombre, lado in lados.items()
        }
        if aspecto is None:
            causas["filas_con_aspecto_ausente"] += 1
        elif max_aspecto is None or aspecto > max_aspecto:
            max_aspecto = aspecto
            mejor_frame_aspecto = {
                "frame_position": fila["frame_position"],
                "timestamp_ns": fila["timestamp_ns"],
                "aspecto": aspecto,
                "aspect_margin": aspecto - ASPECT_MIN,
            }
        for nombre, valor in trunk.items():
            if valor is None:
                lados_ausentes[nombre][_causa_lado_ausente(lados[nombre])] += 1
                continue
            filas_con_trunk_lado[nombre] += 1
            if max_trunk[nombre] is None or valor > max_trunk[nombre]:
                max_trunk[nombre] = valor
            if valor >= TRUNK_MIN_DEG:
                frames_trunk_pasa_lado[nombre] += 1
            if mejor_frame_trunk is None or valor > mejor_frame_trunk["trunk_deg"]:
                mejor_frame_trunk = {
                    "frame_position": fila["frame_position"],
                    "timestamp_ns": fila["timestamp_ns"],
                    "lado": nombre,
                    "trunk_deg": valor,
                    "trunk_margin": valor - TRUNK_MIN_DEG,
                }
        if (
            trunk["izquierdo"] is not None
            and trunk["derecho"] is not None
        ):
            diferencias_lados.append(
                abs(trunk["izquierdo"] - trunk["derecho"])
            )
        if fila["raw_reason"] == "lados_en_conflicto" and aspecto is not None:
            # El motor ya dijo que los lados chocan; registramos cuál ve
            # LYING (trunk y aspecto en paso) sin reclasificar nada.
            for nombre, valor in trunk.items():
                if (
                    valor is not None
                    and valor >= TRUNK_MIN_DEG
                    and aspecto >= ASPECT_MIN
                ):
                    conflictos_lados[nombre] += 1
        if aspecto is not None and (
            trunk["izquierdo"] is not None or trunk["derecho"] is not None
        ):
            filas_usables += 1
        else:
            causas["filas_sin_lado_utilizable"] += 1

    frames_trunk_pasa = 0
    frames_aspecto_pasa = 0
    frames_trunk_solo = 0
    frames_aspecto_solo = 0
    frames_joint = 0
    frames_joint_conflicto = 0
    n_frames_usables = 0
    mejor_frame_conjunto: dict[str, Any] | None = None
    mejor_margen_conjunto: float | None = None
    for posicion, filas in sorted(filas_por_frame.items()):
        trunk_frame: list[float] = []
        aspecto_frame: list[float] = []
        joint_frame = False
        joint_lying_frame = False
        for fila in filas:
            geometria = fila["geometry"]
            aspecto = geometria["bbox_aspect_ratio"]
            if aspecto is not None:
                aspecto_frame.append(aspecto)
            for lado in (geometria["left"], geometria["right"]):
                valor = lado["trunk_angle_deg"]
                if valor is None:
                    continue
                trunk_frame.append(valor)
                if valor >= TRUNK_MIN_DEG and aspecto is not None and aspecto >= ASPECT_MIN:
                    joint_frame = True
                    if fila["raw_posture"] == "LYING":
                        joint_lying_frame = True
        if not trunk_frame and not aspecto_frame:
            continue
        if aspecto_frame and trunk_frame:
            n_frames_usables += 1
        if any(valor >= TRUNK_MIN_DEG for valor in trunk_frame):
            frames_trunk_pasa += 1
        if any(valor >= ASPECT_MIN for valor in aspecto_frame):
            frames_aspecto_pasa += 1
        if any(
            valor >= TRUNK_MIN_DEG
            and (
                fila["geometry"]["bbox_aspect_ratio"] is None
                or fila["geometry"]["bbox_aspect_ratio"] < ASPECT_MIN
            )
            for fila in filas
            for valor in (
                fila["geometry"]["left"]["trunk_angle_deg"],
                fila["geometry"]["right"]["trunk_angle_deg"],
            )
            if valor is not None
        ):
            frames_trunk_solo += 1
        if any(
            fila["geometry"]["bbox_aspect_ratio"] is not None
            and fila["geometry"]["bbox_aspect_ratio"] >= ASPECT_MIN
            and not any(
                valor is not None and valor >= TRUNK_MIN_DEG
                for valor in (
                    fila["geometry"]["left"]["trunk_angle_deg"],
                    fila["geometry"]["right"]["trunk_angle_deg"],
                )
            )
            for fila in filas
        ):
            frames_aspecto_solo += 1
        if joint_frame:
            frames_joint += 1
            if not joint_lying_frame:
                frames_joint_conflicto += 1

        if trunk_frame and aspecto_frame:
            mejor_trunk_frame = max(trunk_frame)
            mejor_aspecto_frame = max(aspecto_frame)
            margen_normalizado = min(
                (mejor_trunk_frame - TRUNK_MIN_DEG) / TRUNK_MIN_DEG,
                (mejor_aspecto_frame - ASPECT_MIN) / ASPECT_MIN,
            )
            if (
                mejor_margen_conjunto is None
                or margen_normalizado > mejor_margen_conjunto
            ):
                mejor_margen_conjunto = margen_normalizado
                mejor_frame_conjunto = {
                    "frame_position": posicion,
                    "timestamp_ns": filas[0]["timestamp_ns"],
                    "mejor_trunk_deg": mejor_trunk_frame,
                    "mejor_aspecto": mejor_aspecto_frame,
                    "trunk_margin": mejor_trunk_frame - TRUNK_MIN_DEG,
                    "aspect_margin": mejor_aspecto_frame - ASPECT_MIN,
                    "margen_conjunto_normalizado": margen_normalizado,
                }

    max_trunk_global = max(
        (valor for valor in max_trunk.values() if valor is not None),
        default=None,
    )
    n_frames = len(frame_records)
    n_frames_sin_tracks = sum(
        1 for record in frame_records if record["tracks_empty"]
    )
    resumen: dict[str, Any] = {
        "event_id": event_id,
        "grupo": grupo,
        "causa_fn": causa_fn,
        "dataset": str(header.get("dataset") or "unknown"),
        "label": str(header.get("label") or ""),
        "escenario": None,
        "n_frames": n_frames,
        "n_track_rows": len(track_rows),
        "n_tracks_distintos": len(
            {fila["track_id"] for fila in track_rows}
        ),
        "n_frames_sin_tracks": n_frames_sin_tracks,
        "n_filas_ausentes_instrumentadas": len(absent_rows),
        "n_filas_usables": filas_usables,
        "fraccion_filas_usables": (
            round(filas_usables / len(track_rows), 4) if track_rows else 0.0
        ),
        "n_frames_usables": n_frames_usables,
        "max_trunk_deg": {
            "izquierdo": _redondear(max_trunk["izquierdo"]),
            "derecho": _redondear(max_trunk["derecho"]),
            "global": _redondear(max_trunk_global),
        },
        "max_aspecto": _redondear(max_aspecto),
        "margenes_max": {
            "trunk_deg": (
                None
                if max_trunk_global is None
                else round(max_trunk_global - TRUNK_MIN_DEG, 4)
            ),
            "aspecto": (
                None
                if max_aspecto is None
                else round(max_aspecto - ASPECT_MIN, 4)
            ),
        },
        "margen_conjunto_normalizado": _redondear(mejor_margen_conjunto),
        "mejor_frame_conjunto": mejor_frame_conjunto,
        "mejor_frame_trunk": mejor_frame_trunk,
        "mejor_frame_aspecto": mejor_frame_aspecto,
        "frames": {
            "trunk_pasa": frames_trunk_pasa,
            "aspecto_pasa": frames_aspecto_pasa,
            "trunk_pasa_aspecto_falla": frames_trunk_solo,
            "aspecto_pasa_sin_trunk": frames_aspecto_solo,
            "joint_mismo_lado_frame": frames_joint,
            "joint_conflicto_lados": frames_joint_conflicto,
            "n_frames_usables": n_frames_usables,
        },
        "pasa_por_separado_sin_joint": bool(
            frames_trunk_pasa and frames_aspecto_pasa and not frames_joint
        ),
        "lados": {
            "izquierdo": {
                "max_trunk_deg": _redondear(max_trunk["izquierdo"]),
                "filas_con_trunk": filas_con_trunk_lado["izquierdo"],
                "frames_trunk_pasa": frames_trunk_pasa_lado["izquierdo"],
                "ausente_por_causa": dict(lados_ausentes["izquierdo"]),
            },
            "derecho": {
                "max_trunk_deg": _redondear(max_trunk["derecho"]),
                "filas_con_trunk": filas_con_trunk_lado["derecho"],
                "frames_trunk_pasa": frames_trunk_pasa_lado["derecho"],
                "ausente_por_causa": dict(lados_ausentes["derecho"]),
            },
            "diferencia_abs_deg": _resumen_percentiles(diferencias_lados),
        },
        "conflictos_lados": {
            "n_filas": sum(conflictos_lados.values()),
            "lado_lying": dict(conflictos_lados),
        },
        "causas_faltantes": {
            "n_filas_track": len(track_rows),
            "filas_usables": filas_usables,
            "filas_con_aspecto_ausente": causas["filas_con_aspecto_ausente"],
            "filas_sin_lado_utilizable": causas[
                "filas_sin_lado_utilizable"
            ],
            "lado_izquierdo_ausente_por_causa": dict(
                lados_ausentes["izquierdo"]
            ),
            "lado_derecho_ausente_por_causa": dict(lados_ausentes["derecho"]),
        },
        "subcausa": None,
        "rachas_b": None,
    }
    if grupo == GRUPO_A:
        resumen["subcausa"] = clasificar_subcausa_a(
            {
                "n_frames_usables": n_frames_usables,
                "trunk_pasa": max_trunk_global is not None
                and max_trunk_global >= TRUNK_MIN_DEG,
                "aspect_pasa": max_aspecto is not None
                and max_aspecto >= ASPECT_MIN,
                "joint_pasa_mismo_lado_frame": frames_joint > 0,
            }
        )
    if grupo == GRUPO_B:
        rachas = _rachas_por_track(
            track_rows,
            confirmacion_ns=confirmacion_ns,
            max_gap_ns=max_gap_ns,
        )
        rachas["confirmacion_ns"] = confirmacion_ns
        rachas["max_gap_ns"] = max_gap_ns
        rachas["subcausa"] = clasificar_subcausa_b(
            {
                "n_runs": rachas["n_runs"],
                "max_run_ns": rachas["max_run_ns"],
                "confirmacion_ns": confirmacion_ns,
                "hay_hueco_rompe_candidato": rachas[
                    "hay_hueco_rompe_candidato"
                ],
                "hay_hueco_track_ausente_corto": rachas[
                    "hay_hueco_track_ausente_corto"
                ],
                "hay_oscilacion_postura": rachas["hay_oscilacion_postura"],
            }
        )
        resumen["subcausa"] = rachas["subcausa"]
        resumen["rachas_b"] = rachas
    return resumen


def _seleccionar_eventos(diagnostico: Mapping[str, Any]) -> list[dict[str, Any]]:
    seleccion: list[dict[str, Any]] = []
    for evento in diagnostico["eventos"]:
        clase = evento.get("clase_s26")
        clasificacion = evento.get("clasificacion_fn") or {}
        causa = clasificacion.get("causa_primaria")
        if clase == "TP_control":
            grupo = GRUPO_TP
        elif clase == "FN_C2" and causa in (GRUPO_A, GRUPO_B):
            grupo = causa
        else:
            continue
        seleccion.append(
            {
                "event_id": evento["event_id"],
                "grupo": grupo,
                "causa_fn": causa if grupo != GRUPO_TP else None,
                "dataset": evento.get("dataset"),
                "label": evento.get("label"),
                "escenario": evento.get("escenario"),
            }
        )
    return seleccion


def recolectar_eventos(
    seleccion: Sequence[Mapping[str, Any]],
    *,
    cache_root: Path,
    cache_id: str,
    split: str,
    confirmacion_ns: int,
    max_gap_ns: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Streamea cada evento seleccionado por el motor real (C2)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for candidato in (ROOT / "src", ROOT / "scripts", ROOT / "experiments" / "s25_motor"):
        if str(candidato) not in sys.path:
            sys.path.insert(0, str(candidato))
    from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
    from trazar_cache_tracks import motor_con_overlay, trazar_evento  # noqa: E402

    cache_dir = Path(cache_root) / cache_id / split
    indice = {ruta.stem: ruta for ruta in sorted(cache_dir.rglob("*.jsonl"))}
    eventos: list[dict[str, Any]] = []
    limitaciones: list[str] = []
    total = len(seleccion)
    for numero, seleccionado in enumerate(seleccion, start=1):
        event_id = str(seleccionado["event_id"])
        ruta = indice.get(event_id)
        if ruta is None:
            limitaciones.append(
                f"evento {event_id} ausente de la caché {cache_id}/{split}"
            )
            continue
        header, frames = _read_event_cache(
            ruta, cache_id=cache_id, split=split
        )
        frame_records: list[dict[str, Any]] = []
        track_rows: list[dict[str, Any]] = []
        absent_rows: list[dict[str, Any]] = []
        for record in trazar_evento(
            header, frames, lambda: motor_con_overlay(None)
        ):
            record_kind = record["record_kind"]
            if record_kind == "frame":
                frame_records.append(record)
            elif record_kind == "track":
                track_rows.append(record)
            elif record_kind == "absent_track":
                # Instrumentación S-A: marcador de ausencia sin geometría,
                # nunca una fila de track.
                absent_rows.append(record)
            else:
                limitaciones.append(
                    f"record_kind desconocido en {event_id}: {record_kind!r}"
                )
        resumen = _resumen_evento(
            event_id,
            str(seleccionado["grupo"]),
            seleccionado["causa_fn"],
            header,
            frame_records,
            track_rows,
            confirmacion_ns=confirmacion_ns,
            max_gap_ns=max_gap_ns,
            absent_rows=absent_rows,
        )
        resumen["dataset"] = str(
            resumen["dataset"] or seleccionado["dataset"] or "unknown"
        )
        resumen["escenario"] = seleccionado["escenario"]
        eventos.append(resumen)
        print(
            f"[{numero}/{total}] {event_id} "
            f"grupo={resumen['grupo']} subcausa={resumen['subcausa']}",
            flush=True,
        )
    return eventos, limitaciones


# ---------------------------------------------------------------------------
# Agregados y recomendaciones
# ---------------------------------------------------------------------------


def _agregar_subcausas(
    eventos: Sequence[Mapping[str, Any]], clave: str
) -> dict[str, dict[str, Any]]:
    agregado: dict[str, dict[str, Any]] = {}
    for evento in eventos:
        subcausa = evento[clave]
        if subcausa is None:
            continue
        entrada = agregado.setdefault(subcausa, {"n": 0, "event_ids": []})
        entrada["n"] += 1
        entrada["event_ids"].append(evento["event_id"])
    return dict(sorted(agregado.items()))


def _valores_por_subcausa(
    eventos: Sequence[Mapping[str, Any]],
    clave_subcausa: str,
    extractor,
) -> dict[str, list[Any]]:
    valores: dict[str, list[Any]] = defaultdict(list)
    for evento in eventos:
        subcausa = evento.get(clave_subcausa)
        if subcausa is None:
            continue
        valor = extractor(evento)
        if valor is not None:
            valores[subcausa].append(valor)
    return valores


def _deficit_trunk(evento: Mapping[str, Any]) -> float | None:
    maximo = evento["max_trunk_deg"]["global"]
    return None if maximo is None else max(0.0, TRUNK_MIN_DEG - maximo)


def _deficit_aspecto(evento: Mapping[str, Any]) -> float | None:
    maximo = evento["max_aspecto"]
    return None if maximo is None else max(0.0, ASPECT_MIN - maximo)


def _agregar_faltantes(
    eventos: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    agregado: Counter[str] = Counter()
    lados: dict[str, Counter[str]] = {
        "izquierdo": Counter(),
        "derecho": Counter(),
    }
    for evento in eventos:
        causas = evento["causas_faltantes"]
        agregado["n_filas_track"] += causas["n_filas_track"]
        agregado["filas_usables"] += causas["filas_usables"]
        agregado["filas_con_aspecto_ausente"] += causas[
            "filas_con_aspecto_ausente"
        ]
        agregado["filas_sin_lado_utilizable"] += causas[
            "filas_sin_lado_utilizable"
        ]
        agregado["n_frames_sin_tracks"] += evento["n_frames_sin_tracks"]
        for nombre, clave in (
            ("izquierdo", "lado_izquierdo_ausente_por_causa"),
            ("derecho", "lado_derecho_ausente_por_causa"),
        ):
            lados[nombre].update(causas[clave])
    return {
        "n_filas_track": agregado["n_filas_track"],
        "filas_usables": agregado["filas_usables"],
        "fraccion_filas_usables": (
            round(agregado["filas_usables"] / agregado["n_filas_track"], 4)
            if agregado["n_filas_track"]
            else 0.0
        ),
        "filas_con_aspecto_ausente": agregado[
            "filas_con_aspecto_ausente"
        ],
        "filas_sin_lado_utilizable": agregado[
            "filas_sin_lado_utilizable"
        ],
        "n_frames_sin_tracks": agregado["n_frames_sin_tracks"],
        "lado_izquierdo_ausente_por_causa": dict(lados["izquierdo"]),
        "lado_derecho_ausente_por_causa": dict(lados["derecho"]),
    }


def _agregar_rachas_b(
    eventos: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    b = [evento for evento in eventos if evento["grupo"] == GRUPO_B]
    if not b:
        return {"n_eventos": 0}
    histograma: Counter[int] = Counter()
    gaps_por_causa: Counter[str] = Counter()
    gaps_ns: list[int] = []
    for evento in b:
        rachas = evento["rachas_b"]
        histograma.update(rachas["histograma_frames"])
        gaps_por_causa.update(rachas["n_gaps_por_causa"])
        gaps_ns.extend(gap["gap_ns"] for gap in rachas["gaps"])
    return {
        "n_eventos": len(b),
        "confirmacion_ns": b[0]["rachas_b"]["confirmacion_ns"],
        "max_gap_ns": b[0]["rachas_b"]["max_gap_ns"],
        "histograma_frames": dict(sorted(histograma.items())),
        "gaps_por_causa": dict(sorted(gaps_por_causa.items())),
        "gap_ns_percentiles": _resumen_percentiles(gaps_ns),
        "n_eventos_con_runs_en_mas_de_un_track": sum(
            1
            for evento in b
            if len(
                [
                    track
                    for track in evento["rachas_b"]["tracks"]
                    if track["n_runs"]
                ]
            )
            > 1
        ),
        "n_eventos_con_gaps": sum(
            1 for evento in b if evento["rachas_b"]["gaps"]
        ),
        "por_evento": {
            evento["event_id"]: {
                "subcausa": evento["rachas_b"]["subcausa"],
                "n_runs": evento["rachas_b"]["n_runs"],
                "max_run_frames": evento["rachas_b"]["max_run_frames"],
                "max_run_ns": evento["rachas_b"]["max_run_ns"],
                "n_tracks_con_lying": evento["rachas_b"][
                    "n_tracks_con_lying"
                ],
                "n_gaps_por_causa": evento["rachas_b"][
                    "n_gaps_por_causa"
                ],
            }
            for evento in b
        },
    }


def _agregar(
    eventos: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    a = [evento for evento in eventos if evento["grupo"] == GRUPO_A]
    b = [evento for evento in eventos if evento["grupo"] == GRUPO_B]
    tp = [evento for evento in eventos if evento["grupo"] == GRUPO_TP]
    subcausas_a = _agregar_subcausas(a, "subcausa")
    subcausas_b = _agregar_subcausas(b, "subcausa")

    deficits_trunk_a1 = [
        _deficit_trunk(evento)
        for evento in a
        if evento["subcausa"] == "A1"
    ]
    deficits_aspecto_a2 = [
        _deficit_aspecto(evento)
        for evento in a
        if evento["subcausa"] == "A2"
    ]
    a_geo = [
        evento
        for evento in a
        if evento["subcausa"] in ("A1", "A2", "A3", "A4", "A4_conflicto_lados")
    ]
    return {
        "n_eventos_por_grupo": {
            "A": len(a),
            "B": len(b),
            "TP_control": len(tp),
        },
        "subcausas_a": subcausas_a,
        "subcausas_b": subcausas_b,
        "margenes_por_subcausa": {
            "A1_trunk_deficit_deg": _resumen_percentiles(deficits_trunk_a1),
            "A2_aspecto_deficit": _resumen_percentiles(deficits_aspecto_a2),
            "A3_trunk_deficit_deg": _resumen_percentiles(
                [
                    _deficit_trunk(evento)
                    for evento in a
                    if evento["subcausa"] == "A3"
                ]
            ),
            "A3_aspecto_deficit": _resumen_percentiles(
                [
                    _deficit_aspecto(evento)
                    for evento in a
                    if evento["subcausa"] == "A3"
                ]
            ),
            "A4_margen_conjunto_normalizado": _resumen_percentiles(
                [
                    evento["margen_conjunto_normalizado"]
                    for evento in a
                    if evento["subcausa"] == "A4"
                ]
            ),
            "A4_conflicto_margen_conjunto_normalizado": _resumen_percentiles(
                [
                    evento["margen_conjunto_normalizado"]
                    for evento in a
                    if evento["subcausa"] == "A4_conflicto_lados"
                ]
            ),
            "A_geometria_margen_conjunto_normalizado": _resumen_percentiles(
                [evento["margen_conjunto_normalizado"] for evento in a_geo]
            ),
            "TP_control_margen_conjunto_normalizado": _resumen_percentiles(
                [evento["margen_conjunto_normalizado"] for evento in tp]
            ),
            "TP_control_max_trunk_deg": _resumen_percentiles(
                [evento["max_trunk_deg"]["global"] for evento in tp]
            ),
            "TP_control_max_aspecto": _resumen_percentiles(
                [evento["max_aspecto"] for evento in tp]
            ),
            "B_max_run_frames": _resumen_percentiles(
                [
                    evento["rachas_b"]["max_run_frames"]
                    for evento in b
                    if evento["rachas_b"]
                ]
            ),
            "B_max_run_ns": _resumen_percentiles(
                [
                    evento["rachas_b"]["max_run_ns"]
                    for evento in b
                    if evento["rachas_b"]
                ]
            ),
        },
        "faltantes": _agregar_faltantes(eventos),
        "rachas_b": _agregar_rachas_b(eventos),
        "diferencia_lados_deg_A": _resumen_percentiles(
            [
                evento["lados"]["diferencia_abs_deg"].get("mediana")
                for evento in a
            ]
        ),
    }


def _veredicto(justificado: bool, refutado: bool) -> str:
    if justificado:
        return "JUSTIFIED"
    if refutado:
        return "REFUTED"
    return "INSUFFICIENT"


def evaluar_variantes(
    eventos: Sequence[Mapping[str, Any]], agregados: Mapping[str, Any]
) -> dict[str, Any]:
    """Matriz de variantes F5 a partir de las subcausas y percentiles.

    Reglas de arranque (heurísticas documentadas, no calibradas):
    continua JUSTIFIED si hay >=3 eventos A con geometría, A5 <= 2 y la
    mediana del margen conjunto normalizado de A1-A4 >= -0.5; REFUTED si
    A5 domina (>=8) o hay <2 eventos con geometría o la mediana < -1.0.
    lado-fiable JUSTIFIED con >=2 conflictos de lados; REFUTED sin
    conflictos. histéresis JUSTIFIED si B1+B3 >= 3 y supera a B2; REFUTED
    si B1+B3 == 0 o B2 los supera.
    """
    sub_a = agregados["subcausas_a"]
    sub_b = agregados["subcausas_b"]

    def n_a(clave: str) -> int:
        return sub_a.get(clave, {}).get("n", 0)

    def n_b(clave: str) -> int:
        return sub_b.get(clave, {}).get("n", 0)

    n_a_geo = sum(
        n_a(clave) for clave in ("A1", "A2", "A3", "A4", "A4_conflicto_lados")
    )
    pct = agregados["margenes_por_subcausa"]
    mediana_conj = pct["A_geometria_margen_conjunto_normalizado"].get("mediana")
    # La puntuación continua solo puede aspirar a los eventos bloqueados por
    # geometría (A1-A4); A4_conflicto_lados necesita elegir lado, no compensar.
    mediana_continua = _percentil(
        [
            evento["margen_conjunto_normalizado"]
            for evento in eventos
            if evento["grupo"] == GRUPO_A
            and evento["subcausa"] in ("A1", "A2", "A3", "A4")
            and evento["margen_conjunto_normalizado"] is not None
        ],
        50,
    )
    tp_p25 = pct["TP_control_margen_conjunto_normalizado"].get("p25")
    tp_min = pct["TP_control_margen_conjunto_normalizado"].get("min")

    just_continua = (
        n_a_geo >= 3
        and n_a("A5") <= 2
        and mediana_continua is not None
        and mediana_continua >= -0.5
    )
    ref_continua = (
        n_a("A5") >= 8
        or n_a_geo < 2
        or (mediana_continua is not None and mediana_continua < -1.0)
    )
    # Cobertura con tau = 0 (joint a nivel de frame sin margen extra) y
    # rango de arranque hasta el mínimo observado en TP control.
    cobertura_tau_0 = sum(
        1
        for evento in eventos
        if evento["grupo"] == GRUPO_A
        and evento["margen_conjunto_normalizado"] is not None
        and evento["margen_conjunto_normalizado"] >= 0.0
    )
    rango_trunk = None
    if pct["A1_trunk_deficit_deg"].get("n"):
        rango_trunk = [
            round(TRUNK_MIN_DEG - pct["A1_trunk_deficit_deg"]["mediana"], 2),
            TRUNK_MIN_DEG,
        ]
    rango_aspecto = None
    if pct["A2_aspecto_deficit"].get("n"):
        rango_aspecto = [
            round(ASPECT_MIN - pct["A2_aspecto_deficit"]["mediana"], 3),
            ASPECT_MIN,
        ]

    n_conflictos = n_a("A4_conflicto_lados")
    just_lado = n_conflictos >= 2
    ref_lado = n_conflictos == 0
    lados_lying_conflicto: Counter[str] = Counter()
    for evento in eventos:
        if evento["grupo"] == GRUPO_A:
            lados_lying_conflicto.update(
                evento["conflictos_lados"]["lado_lying"]
            )
    n_asimetria = sum(
        1
        for evento in eventos
        if evento["grupo"] == GRUPO_A
        and evento["lados"]["izquierdo"]["max_trunk_deg"] is not None
        and evento["lados"]["derecho"]["max_trunk_deg"] is not None
        and (
            (
                evento["lados"]["izquierdo"]["max_trunk_deg"] >= TRUNK_MIN_DEG
            )
            != (
                evento["lados"]["derecho"]["max_trunk_deg"] >= TRUNK_MIN_DEG
            )
        )
    )
    desempate = agregados["diferencia_lados_deg_A"].get("mediana")

    b1, b2, b3 = n_b("B1"), n_b("B2"), n_b("B3")
    b0 = n_b("B0_racha_suficiente_sin_estabilizar")
    just_histeresis = (b1 + b3) >= 3 and (b1 + b3) > b2
    ref_histeresis = (b1 + b3) == 0 or b2 > (b1 + b3)
    gap_percentiles = agregados["rachas_b"].get("gap_ns_percentiles", {})

    ninguna_forzada = n_a("A5") >= 8
    return {
        "ninguna_variante_forzada": ninguna_forzada,
        "nota_global": (
            "A5 domina: la causa principal es ausencia de detecciones o "
            "features de pose; ninguna variante geométrica debería forzarse."
            if ninguna_forzada
            else "Hay geometría suficiente para evaluar variantes; ver "
            "veredictos y rangos de arranque."
        ),
        "continua": {
            "veredicto": _veredicto(just_continua, ref_continua),
            "motivo": (
                f"A con geometría={n_a_geo}, A5={n_a('A5')}, "
                f"mediana margen conjunto A1-A4={mediana_continua} "
                f"(pool A={mediana_conj})"
            ),
            "evidencia": {
                "n_a_con_geometria": n_a_geo,
                "n_a5": n_a("A5"),
                "mediana_margen_conjunto_a1_a4": mediana_continua,
                "mediana_margen_conjunto_pool_a": mediana_conj,
                "p25_margen_conjunto_tp_control": tp_p25,
                "min_margen_conjunto_tp_control": tp_min,
                "cobertura_eventos_a_con_tau_0": cobertura_tau_0,
            },
            "rango_arranque_sugerido": {
                "tau_normalizado_rango": (
                    [0.0, tp_min] if tp_min is not None else None
                ),
                "trunk_min_efectivo_deg": rango_trunk,
                "aspect_min_efectivo": rango_aspecto,
                "nota": (
                    "Score continuo con márgenes normalizados "
                    "n_trunk=(trunk-25)/25 y n_aspect=(aspect-0.8)/0.8; "
                    "tau de arranque entre 0 (joint justo a nivel de frame) "
                    "y el mínimo de TP control, no un barrido."
                ),
            },
        },
        "lado_fiable": {
            "veredicto": _veredicto(just_lado, ref_lado),
            "motivo": (
                f"conflictos de lados en A={n_conflictos}, "
                f"asimetría de lados en A={n_asimetria}"
            ),
            "evidencia": {
                "n_a4_conflicto_lados": n_conflictos,
                "n_eventos_a_con_asimetria_de_lados": n_asimetria,
                "lado_lying_en_conflictos": dict(lados_lying_conflicto),
                "mediana_diferencia_lados_deg": desempate,
            },
            "rango_arranque_sugerido": {
                "umbral_desempate_deg": desempate,
                "nota": (
                    "Preferir el lado con mayor trunk_angle_deg solo si la "
                    "diferencia supera el umbral; sin conflictos no hay "
                    "rango que proponer."
                    if n_conflictos == 0
                    else "Umbral derivado de la mediana de |trunk_izq - "
                    "trunk_der| en frames con ambos lados."
                ),
            },
        },
        "histeresis": {
            "veredicto": _veredicto(just_histeresis, ref_histeresis),
            "motivo": (
                f"B1={b1}, B2={b2}, B3={b3}, B0={b0}"
            ),
            "evidencia": {
                "n_b1_oscilacion": b1,
                "n_b2_racha_corta": b2,
                "n_b3_hueco": b3,
                "n_b0_anomalia": b0,
                "n_eventos_con_runs_en_mas_de_un_track": agregados[
                    "rachas_b"
                ].get("n_eventos_con_runs_en_mas_de_un_track"),
                "n_eventos_con_gaps": agregados["rachas_b"].get(
                    "n_eventos_con_gaps"
                ),
                "confirmacion_ns": agregados["rachas_b"].get(
                    "confirmacion_ns"
                ),
                "max_gap_ns": agregados["rachas_b"].get("max_gap_ns"),
            },
            "rango_arranque_sugerido": {
                "ventana_retencion_gap_ns": (
                    [
                        gap_percentiles.get("p25"),
                        gap_percentiles.get("p75"),
                    ]
                    if gap_percentiles.get("n")
                    else None
                ),
                "nota": (
                    "Retener el candidato a través de huecos de hasta p75 "
                    "del gap observado, con tope max_gap_ns; confirmación "
                    "base 125 ms sin cambiar."
                ),
            },
        },
    }


# ---------------------------------------------------------------------------
# Entrada
# ---------------------------------------------------------------------------


def _configuracion_c2() -> tuple[float, float, int, int, str]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for candidato in (ROOT / "src", ROOT / "scripts", ROOT / "experiments" / "s25_motor"):
        if str(candidato) not in sys.path:
            sys.path.insert(0, str(candidato))
    from entrega_v2.reglas.configuracion import (  # noqa: E402
        StabilizationRuleSettings,
        load_shadow_rule_settings,
    )

    settings = load_shadow_rule_settings(RUTA_CONFIG_VISOR)
    fuente = (
        "configs/visor_prueba.json stabilization.confirmation_ns (C2 en el "
        "visor); el default de StabilizationRuleSettings es "
        f"{StabilizationRuleSettings().confirmation_ns} ns y NO se usa"
    )
    return (
        settings.posture.lying_trunk_min_deg,
        settings.posture.lying_bbox_aspect_min,
        settings.stabilization.confirmation_ns,
        settings.stabilization.max_gap_ns,
        fuente,
    )


def construir_salida(
    eventos: Sequence[Mapping[str, Any]],
    limitaciones: Sequence[str],
    *,
    cache_id: str,
    trunk_min: float,
    aspect_min: float,
    confirmacion_ns: int,
    max_gap_ns: int,
    fuente_confirmacion: str,
) -> dict[str, Any]:
    agregados = _agregar(eventos)
    agregados["faltantes_por_grupo"] = {
        grupo: _agregar_faltantes(
            [evento for evento in eventos if evento["grupo"] == grupo]
        )
        for grupo in (GRUPO_A, GRUPO_B, GRUPO_TP)
    }
    return {
        "schema_version": 1,
        "tarea": (
            "S27/F5 paso 1: diagnóstico de márgenes geométricos de A15/B6 "
            "más controles TP bajo C2 sobre la caché definitiva"
        ),
        "cache_definitiva_id": cache_id,
        "split": SPLIT,
        "metadata": {
            "descripcion": (
                "Replay por evento de la caché definitiva (train, solo "
                "lectura) a través de trazar_evento con el motor real del "
                "visor y C2; geometría por lado tomada verbatim de las filas "
                "de track. Sin cambios en src/ ni variantes implementadas."
            ),
            "fuente_eventos": str(RUTA_DIAGNOSTICO_S26.relative_to(ROOT)),
            "configuracion": {
                "ruta": str(RUTA_CONFIG_VISOR.relative_to(ROOT)),
                "lying_trunk_min_deg": trunk_min,
                "lying_bbox_aspect_min": aspect_min,
                "confirmacion_estabilizador_ns": confirmacion_ns,
                "max_gap_estabilizador_ns": max_gap_ns,
                "fuente_confirmacion": fuente_confirmacion,
            },
            "definiciones": {
                "margen": (
                    "trunk_margin = trunk_angle_deg - 25; aspect_margin = "
                    "aspect - 0.8; el criterio pasa si margen >= 0 "
                    "(inclusivo, igual que _classify_side)."
                ),
                "fila_usable": (
                    "fila de track con aspecto de bbox y al menos un lado "
                    "con trunk_angle_deg presentes."
                ),
                "joint": (
                    "mismo frame, misma fila y mismo lado con trunk >= 25 y "
                    "aspecto >= 0.8."
                ),
                "mejor_frame_conjunto": (
                    "frame que maximiza min((trunk-25)/25, "
                    "(aspect-0.8)/0.8) usando el mejor trunk del frame."
                ),
                "margen_conjunto_normalizado": (
                    "máximo sobre frames de min(trunk normalizado, aspecto "
                    "normalizado) usando el mejor trunk y el mejor aspecto "
                    "del frame; > 0 implica que ambos criterios pasan en el "
                    "frame, NO necesariamente en la misma fila+lado."
                ),
            },
            "prioridad_subcausas_a": [
                "A5 si n_frames_usables == 0 (ningún frame con aspecto y al menos un lado con trunk)",
                "A3 si ni trunk ni aspecto pasan en ningún frame",
                "A1 si aspecto pasa y trunk nunca",
                "A2 si trunk pasa y aspecto nunca",
                "A4 si ambos pasan por separado pero nunca en el mismo frame+lado",
                "A4_conflicto_lados residual si el joint existe (solo posible con lados en conflicto porque A implica nunca LYING raw); se cuenta aparte",
            ],
            "prioridad_subcausas_b": [
                "B0_racha_suficiente_sin_estabilizar si max_run_ns >= confirmación (anomalía)",
                "B3 si n_runs >= 2 y hay huecos que rompen el candidato (UNKNOWN, track ausente largo o mixto) o hueco de track ausente corto",
                "B1 si n_runs >= 2 (fragmentación multi-racha sin esos huecos; puede ser en tracks distintos, no implica alternancia temporal en el mismo track)",
                "B2 en el resto (racha única o pocas)",
            ],
            "reglas_variantes": (
                "Ver evaluar_variantes: heurísticas de arranque documentadas "
                "en el propio código, no calibradas ni barridas."
            ),
        },
        "eventos": list(eventos),
        "agregados": agregados,
        "recomendaciones": evaluar_variantes(eventos, agregados),
        "limitaciones": [
            "La geometría es la del detector cacheado: errores de keypoints no se separan de errores de umbral.",
            "Las rachas B se miden por track del motor; una re-asociación con track nuevo no se une.",
            "No se usan test/holdout/test_real; solo train.",
            *limitaciones,
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    diagnostico = json.loads(
        RUTA_DIAGNOSTICO_S26.read_text(encoding="utf-8")
    )
    cache_id = str(diagnostico["cache_definitiva_id"])
    seleccion = _seleccionar_eventos(diagnostico)
    (
        trunk_min,
        aspect_min,
        confirmacion_ns,
        max_gap_ns,
        fuente_confirmacion,
    ) = _configuracion_c2()
    eventos, limitaciones = recolectar_eventos(
        seleccion,
        cache_root=CACHE_ROOT,
        cache_id=cache_id,
        split=SPLIT,
        confirmacion_ns=confirmacion_ns,
        max_gap_ns=max_gap_ns,
    )
    salida = construir_salida(
        eventos,
        limitaciones,
        cache_id=cache_id,
        trunk_min=trunk_min,
        aspect_min=aspect_min,
        confirmacion_ns=confirmacion_ns,
        max_gap_ns=max_gap_ns,
        fuente_confirmacion=fuente_confirmacion,
    )
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    RUTA_SALIDA.write_text(
        json.dumps(salida, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"escrito {RUTA_SALIDA.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
