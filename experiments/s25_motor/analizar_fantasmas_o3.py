"""O3 (S25/T40): experimental characterization of ghost detections.

Replays a deterministic selection of train events from the definitive
prediction cache through the O1 trace glue (`trazar_evento` with the default
visor multi-track factory) and computes per-track features FROM TRACE ROWS
ONLY (present rows; absence is simply no row, nothing is interpolated).

This is characterization only: no filter, threshold or classifier is
implemented in any motor, and no value here is tuned to separate ghosts.
Where ghost feature ranges do not overlap a comparison group, the result is
reported as a candidate hypothesis with its counterexample count.

Static-stretch definition: a maximal run of present rows with consecutive
frame positions (absence breaks the run) whose bbox-centre range is at most
RADIO_ESTATICO_PX (15 px) on both axes. Justification: 15 px covers the
bbox jitter observed on long-lived static objects while remaining a small
fraction (roughly 3-10 %) of typical bbox heights in these traces
(150-500 px), so a person who walks or falls before becoming still cannot
satisfy it over the moving part. It is a descriptive definition, reported
in the output metadata, not a suppression rule.

Known-ghost track identification is manual ground truth supplied by the
task (brown chair in Subject_1_Fall_07, hanging clothes in
Subject_3_ADL_07), cross-checked against the traces: in both events the
labelled tracks are the secondary tracks (not the event's longest-lived
principal track), sit at a fixed left-side centre, and are labelled
STANDING by the raw posture almost always.

Run (from the repo root, CPU, single thread):
    python -B experiments/s25_motor/analizar_fantasmas_o3.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

from experiments.s25_motor.trazar_cache_tracks import trazar_evento  # noqa: E402

CACHE_DEFINITIVA_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"

RADIO_ESTATICO_PX = 15.0
FALLEN_STATIC_MIN_NS = 3_000_000_000  # permanencia persistencia (3 s) as reference
FALLEN_STATIC_MAX = 20
MULTI_MAX = 30
LE2I_MAX = 10
LE2I_MIN_FRAC = 0.5

EVENTOS_FANTASMA_CONOCIDOS = (
    "gmdcsa24__Subject_1_Fall_07",
    "gmdcsa24__Subject_3_ADL_07",
)
# Manual identification (task statement + trace cross-check, see docstring):
# Fall_07 track 2 and its re-acquisition track 3 are the brown chair;
# ADL_07 track 2 is the hanging clothes.
TRACKS_FANTASMA_MANUALES = {
    "gmdcsa24__Subject_1_Fall_07": (2, 3),
    "gmdcsa24__Subject_3_ADL_07": (2,),
}

CAMPOS_AGREGADO = [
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
    "co_presence_fraction",
    "mean_iou_longest_other",
]


# --------------------------------------------------------------------------
# Per-track features (present rows only)
# --------------------------------------------------------------------------

def centro_bbox(bbox: Sequence[float]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _fracciones(valores: Sequence[Any]) -> dict[str, float]:
    if not valores:
        return {}
    conteo = Counter(str(v) for v in valores)
    return {k: conteo[k] / len(valores) for k in sorted(conteo)}


def _longest_run(filas: Sequence[Mapping[str, Any]], campo: str, valor: str) -> int:
    """Longest run of present rows with consecutive frame positions."""
    mejor = 0
    actual = 0
    anterior_pos = None
    for fila in filas:
        if str(fila.get(campo)) == valor and (
            anterior_pos is None or int(fila["frame_position"]) == anterior_pos + 1
        ):
            actual += 1
        elif str(fila.get(campo)) == valor:
            actual = 1
        else:
            actual = 0
        mejor = max(mejor, actual)
        anterior_pos = int(fila["frame_position"]) if actual else anterior_pos
        if str(fila.get(campo)) != valor:
            anterior_pos = int(fila["frame_position"])
    return mejor


def longest_static_stretch(
    filas: Sequence[Mapping[str, Any]], radio_px: float = RADIO_ESTATICO_PX
) -> dict[str, Any]:
    """Longest run of present rows, consecutive positions, centre range <= radio."""
    mejor = {"frames": 0, "start_index": None, "end_index": None}
    n = len(filas)
    centros = [centro_bbox(f["bbox"]) for f in filas]
    for inicio in range(n):
        min_cx = max_cx = centros[inicio][0]
        min_cy = max_cy = centros[inicio][1]
        for fin in range(inicio, n):
            if fin > inicio:
                if int(filas[fin]["frame_position"]) != int(filas[fin - 1]["frame_position"]) + 1:
                    break
                min_cx = min(min_cx, centros[fin][0])
                max_cx = max(max_cx, centros[fin][0])
                min_cy = min(min_cy, centros[fin][1])
                max_cy = max(max_cy, centros[fin][1])
                if max_cx - min_cx > radio_px or max_cy - min_cy > radio_px:
                    break
            if fin - inicio + 1 > mejor["frames"]:
                mejor = {"frames": fin - inicio + 1, "start_index": inicio, "end_index": fin}
    return mejor


def caracteristicas_track(
    filas_entrada: Sequence[Mapping[str, Any]], n_frames_evento: int | None = None
) -> dict[str, Any]:
    """Single-track features from its present trace rows, in file order."""
    filas = sorted(filas_entrada, key=lambda f: int(f["frame_position"]))
    n = len(filas)
    if n == 0:
        return {"n_present": 0}
    centros = [centro_bbox(f["bbox"]) for f in filas]
    xs = [c[0] for c in centros]
    ys = [c[1] for c in centros]
    ws = [float(f["bbox"][2]) - float(f["bbox"][0]) for f in filas]
    hs = [float(f["bbox"][3]) - float(f["bbox"][1]) for f in filas]
    pasos = [
        ((xs[i] - xs[i - 1]) ** 2 + (ys[i] - ys[i - 1]) ** 2) ** 0.5
        for i in range(1, n)
    ]
    velocidades = []
    for i in range(1, n):
        dt_ns = int(filas[i]["timestamp_ns"]) - int(filas[i - 1]["timestamp_ns"])
        if dt_ns > 0:
            velocidades.append(pasos[i - 1] / (dt_ns / 1e9))
    media_mitad = n / 2
    path_primera_mitad = sum(p for i, p in enumerate(pasos) if i < media_mitad)

    estatico = longest_static_stretch(filas)
    idx_ini = estatico["start_index"]
    idx_fin = estatico["end_index"]
    if idx_ini is None:
        path_antes = sum(pasos)
        path_dentro = 0.0
    else:
        path_antes = sum(pasos[:idx_ini])
        path_dentro = sum(pasos[idx_ini:idx_fin]) if idx_fin is not None else 0.0

    fracc_raw = _fracciones([f.get("raw_posture") for f in filas])
    fracc_estab = _fracciones([f.get("stabilized_posture") for f in filas])
    secuencia_estab = [str(f.get("stabilized_posture")) for f in filas]
    kp_valores = [
        float(kp[2])
        for f in filas
        for kp in (f.get("keypoints") or [])
        if kp is not None and len(kp) >= 3 and kp[2] is not None
    ]
    span_ns = int(filas[-1]["timestamp_ns"]) - int(filas[0]["timestamp_ns"])

    def _rel_rango(valores):
        media = statistics.mean(valores) if valores else 0.0
        return (max(valores) - min(valores)) / media if media > 0 else None

    return {
        "track_id": int(filas[0]["track_id"]),
        "n_present": n,
        "first_frame_position": int(filas[0]["frame_position"]),
        "last_frame_position": int(filas[-1]["frame_position"]),
        "timestamp_span_ns": span_ns,
        "timestamp_span_s": span_ns / 1e9,
        "hits_max": max(int(f.get("hits") or 0) for f in filas),
        "presence_fraction_event": (n / n_frames_evento) if n_frames_evento else None,
        "cx_range_px": max(xs) - min(xs),
        "cy_range_px": max(ys) - min(ys),
        "path_total_px": sum(pasos),
        "path_mean_step_px": (sum(pasos) / len(pasos)) if pasos else 0.0,
        # Glue-derived from present rows only; labelled as derived everywhere.
        "max_centre_speed_px_s_derived": max(velocidades) if velocidades else None,
        "w_mean_px": statistics.mean(ws) if ws else None,
        "h_mean_px": statistics.mean(hs) if hs else None,
        "w_rel_range": _rel_rango(ws),
        "h_rel_range": _rel_rango(hs),
        "fracciones_raw": fracc_raw,
        "fracciones_estabilizada": fracc_estab,
        "raw_standing_fraction": fracc_raw.get("STANDING", 0.0),
        "raw_lying_fraction": fracc_raw.get("LYING", 0.0),
        "raw_unknown_fraction": fracc_raw.get("UNKNOWN", 0.0),
        "estab_standing_fraction": fracc_estab.get("STANDING", 0.0),
        "estab_lying_fraction": fracc_estab.get("LYING", 0.0),
        "estab_unknown_fraction": fracc_estab.get("UNKNOWN", 0.0),
        "n_transiciones_estabilizada": sum(
            1 for a, b in zip(secuencia_estab, secuencia_estab[1:]) if a != b
        ),
        "longest_standing_run_estab_frames": _longest_run(
            filas, "stabilized_posture", "STANDING"
        ),
        "longest_standing_run_raw_frames": _longest_run(filas, "raw_posture", "STANDING"),
        "longest_static_frames": estatico["frames"],
        "longest_static_fraction": (estatico["frames"] / n) if n else 0.0,
        "longest_static_start_frame_position": (
            int(filas[idx_ini]["frame_position"]) if idx_ini is not None else None
        ),
        "longest_static_end_frame_position": (
            int(filas[idx_fin]["frame_position"]) if idx_fin is not None else None
        ),
        "longest_static_span_ns": (
            int(filas[idx_fin]["timestamp_ns"]) - int(filas[idx_ini]["timestamp_ns"])
            if idx_ini is not None and idx_fin is not None
            else None
        ),
        "path_first_half_px": path_primera_mitad,
        "path_second_half_px": sum(pasos) - path_primera_mitad,
        "path_before_longest_static_px": path_antes,
        "path_inside_longest_static_px": path_dentro,
        "det_conf_mean": statistics.mean(float(f["confidence"]) for f in filas),
        "kp_conf_mean": statistics.mean(kp_valores) if kp_valores else None,
        "ever_candidate": any(str(f.get("fall_status")) == "CANDIDATE" for f in filas),
        "ever_confirmed_status": any(
            str(f.get("fall_status")) == "CONFIRMED" for f in filas
        ),
        "is_confirming_track": any(f.get("fall_event_ns") is not None for f in filas),
        "first_confirmed_frame_position": next(
            (
                int(f["frame_position"])
                for f in filas
                if f.get("fall_event_ns") is not None
            ),
            None,
        ),
    }


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def caracteristicas_evento(
    filas_track: Sequence[Mapping[str, Any]],
    filas_frame: Sequence[Mapping[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Per-track features plus event-context fields (co-presence, IoU, primary)."""
    por_track: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for fila in filas_track:
        por_track[int(fila["track_id"])].append(fila)
    n_frames = len(filas_frame)
    frame_por_pos = {int(f["frame_position"]): f for f in filas_frame}
    posiciones_por_track = {
        tid: {int(f["frame_position"]): f for f in filas}
        for tid, filas in por_track.items()
    }

    # Principal track: longest-lived (most present rows; tie -> lowest id).
    principal_id = None
    if por_track:
        principal_id = sorted(
            por_track, key=lambda tid: (-len(por_track[tid]), tid)
        )[0]

    # Tracks first-confirming at each frame, for primary derivation.
    primeros_confirmantes: dict[int, list[int]] = defaultdict(list)
    base: dict[int, dict[str, Any]] = {}
    for tid, filas in por_track.items():
        feats = caracteristicas_track(filas, n_frames_evento=n_frames)
        base[tid] = feats
        if feats.get("first_confirmed_frame_position") is not None:
            primeros_confirmantes[feats["first_confirmed_frame_position"]].append(tid)

    for tid, feats in base.items():
        tid_int = int(tid)
        posiciones = posiciones_por_track[tid_int]
        copresentes = sum(
            1
            for pos in posiciones
            if any(
                otro != tid_int and pos in posiciones_por_track[otro]
                for otro in posiciones_por_track
            )
        )
        feats["co_presence_fraction"] = (
            copresentes / len(posiciones) if posiciones else None
        )
        feats["is_principal_track"] = tid_int == principal_id

        # Mean IoU with the longest-lived other track when co-present.
        otros = [o for o in por_track if o != tid_int]
        if otros:
            ref = sorted(otros, key=lambda o: (-len(por_track[o]), o))[0]
            ious = [
                _iou(
                    posiciones[pos]["bbox"],
                    posiciones_por_track[ref][pos]["bbox"],
                )
                for pos in posiciones
                if pos in posiciones_por_track[ref]
            ]
            feats["reference_other_track_id"] = int(ref)
            feats["n_copresent_with_reference"] = len(ious)
            feats["mean_iou_longest_other"] = (
                statistics.mean(ious) if ious else None
            )
        else:
            feats["reference_other_track_id"] = None
            feats["n_copresent_with_reference"] = 0
            feats["mean_iou_longest_other"] = None

        # Primary-confirming derivation from frame rows: True only when this
        # track first confirms at a frame whose fall_primario_evento is true
        # and it is the unique track first-confirming there; False when it
        # confirms at a non-primary frame; None when not confirming/ambiguous.
        if not feats.get("is_confirming_track"):
            feats["is_primary_confirming_derived"] = None
        else:
            pos_conf = feats["first_confirmed_frame_position"]
            frame_conf = frame_por_pos.get(pos_conf)
            if frame_conf is None:
                feats["is_primary_confirming_derived"] = None
            elif not frame_conf.get("fall_primario_evento"):
                feats["is_primary_confirming_derived"] = False
            elif len(primeros_confirmantes.get(pos_conf, [])) == 1:
                feats["is_primary_confirming_derived"] = True
            else:
                feats["is_primary_confirming_derived"] = None
    return base


# --------------------------------------------------------------------------
# Deterministic selection (pure functions over scan/calibration data)
# --------------------------------------------------------------------------

def _stride(ordenados: Sequence[str], limite: int) -> list[str]:
    if len(ordenados) <= limite:
        return list(ordenados)
    return [ordenados[(i * len(ordenados)) // limite] for i in range(limite)]


def seleccionar_muestra_multideteccion(
    conteos: Sequence[Mapping[str, Any]],
    limite: int = MULTI_MAX,
    excluidos: frozenset[str] = frozenset(EVENTOS_FANTASMA_CONOCIDOS),
) -> list[dict[str, Any]]:
    """Highest multi-detection fraction; deterministic tie-break by event_id."""
    candidatos = [
        dict(c) for c in conteos if str(c["event_id"]) not in excluidos
    ]
    ordenados = sorted(
        candidatos,
        key=lambda c: (-float(c["fraccion_multidet"]), str(c["event_id"])),
    )
    return ordenados[:limite]


def seleccionar_le2i_presunta(
    conteos: Sequence[Mapping[str, Any]],
    ya_seleccionados: frozenset[str] = frozenset(),
    limite: int = LE2I_MAX,
) -> list[dict[str, Any]]:
    """le2i Office/Coffee_room events with multi fraction >= 0.5 (scan bound).

    A frame with >=2 tracks requires >=2 detections that became tracks, so
    the scan multi-detection fraction is an upper bound for the
    >=2-tracks fraction; events below 0.5 at scan level cannot qualify.
    """
    candidatos = [
        dict(c)
        for c in conteos
        if str(c["event_id"]).startswith("le2i__")
        and ("Office" in str(c["event_id"]) or "Coffee_room" in str(c["event_id"]))
        and float(c["fraccion_multidet"]) >= LE2I_MIN_FRAC
        and str(c["event_id"]) not in ya_seleccionados
    ]
    return sorted(
        candidatos,
        key=lambda c: (-float(c["fraccion_multidet"]), str(c["event_id"])),
    )[:limite]


def seleccionar_fallen_static(
    eventos_calibracion: Sequence[Mapping[str, Any]],
    longest_lying_o2: Mapping[str, Any] | None = None,
    limite: int = FALLEN_STATIC_MAX,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """TP fallen-static controls: long stabilized LYING, deterministic stride.

    Primary source: O2 diagnosis longest stabilized LYING per event
    (>= 3 s reference, the permanencia persistencia). Fallback (O2 absent):
    calibracion span_lying_sombra_max_s >= 3.0 s. Within the filtered pool,
    ids sorted ascending and a fixed stride floor(i*n/limite) picks.
    """
    tp = [
        e
        for e in eventos_calibracion
        if e.get("label") == "fall" and bool(e.get("predicho_sombra"))
    ]
    if longest_lying_o2 is not None:
        pool = [
            e
            for e in tp
            if float(longest_lying_o2.get(str(e["event_id"]), 0) or 0)
            >= FALLEN_STATIC_MIN_NS
        ]
        fuente = "o2_estabilizado_lying_longest_ns>=3s"
    else:
        pool = [
            e
            for e in tp
            if float(e.get("span_lying_sombra_max_s") or 0) >= 3.0
        ]
        fuente = "calibracion_span_lying_sombra_max_s>=3s_fallback"
    pool_ordenado = sorted(pool, key=lambda e: str(e["event_id"]))
    elegidos_ids = _stride([str(e["event_id"]) for e in pool_ordenado], limite)
    por_id = {str(e["event_id"]): e for e in pool_ordenado}
    elegidos = [dict(por_id[eid]) for eid in elegidos_ids]
    info = {
        "fuente_seleccion": fuente,
        "umbral_referencia": ">=3 s (persistencia de permanencia) en la fuente indicada",
        "n_tp_calibracion": len(tp),
        "en_o2_disponible": longest_lying_o2 is not None,
        "n_pool_filtrado": len(pool_ordenado),
        "n_elegidos": len(elegidos),
    }
    return elegidos, info


# --------------------------------------------------------------------------
# Aggregates and separability (descriptive, no tuning)
# --------------------------------------------------------------------------

def resumen_grupo(
    lista: Sequence[Mapping[str, Any]], campos: Sequence[str] = CAMPOS_AGREGADO
) -> dict[str, Any]:
    salida: dict[str, Any] = {}
    for campo in campos:
        valores = [
            float(f[campo])
            for f in lista
            if f.get(campo) is not None
        ]
        if valores:
            salida[campo] = {
                "n": len(valores),
                "mediana": statistics.median(valores),
                "min": min(valores),
                "max": max(valores),
            }
        else:
            salida[campo] = {"n": 0, "mediana": None, "min": None, "max": None}
    return salida


def _etiqueta_track(event_id: str, track_id: Any) -> str:
    return f"{event_id}#track={track_id}"


def analizar_separabilidad(
    fantasmas: Sequence[Mapping[str, Any]],
    primarios: Sequence[Mapping[str, Any]],
    secundarios: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Ghost-range overlap per feature + one descriptive combination.

    A feature is reported as a candidate hypothesis only when zero
    comparison tracks fall inside the observed ghost range; the count and
    the counterexample ids are always reported. Nothing is tuned: ranges
    are the observed ghost min/max verbatim.
    """
    def _ids_dentro(lista, campo, lo, hi):
        ids = []
        for f in lista:
            valor = f.get(campo)
            if valor is not None and lo <= float(valor) <= hi:
                ids.append(_etiqueta_track(str(f.get("event_id")), f.get("track_id")))
        return sorted(ids)

    tabla = []
    for campo in CAMPOS_AGREGADO:
        valores_g = [
            float(f[campo]) for f in fantasmas if f.get(campo) is not None
        ]
        if not valores_g:
            continue
        lo, hi = min(valores_g), max(valores_g)
        contra_prim = _ids_dentro(primarios, campo, lo, hi)
        contra_sec = _ids_dentro(secundarios, campo, lo, hi)
        tabla.append(
            {
                "feature": campo,
                "fantasma_min": lo,
                "fantasma_max": hi,
                "fantasma_n": len(valores_g),
                "n_primarios_fallen_dentro_rango_fantasma": len(contra_prim),
                "contraejemplos_primarios": contra_prim,
                "n_secundarios_multi_dentro_rango_fantasma": len(contra_sec),
                "contraejemplos_secundarios": contra_sec,
                "veredicto": (
                    "candidata_sin_contraejemplos_en_muestra"
                    if not contra_prim and not contra_sec
                    else "solapa_con_reales_o_caidos"
                ),
            }
        )

    # Descriptive combination from the ghosts' defining traits (static,
    # standing, no movement before the static stretch): joint ghost ranges.
    combo_campos = [
        "longest_static_fraction",
        "estab_standing_fraction",
        "path_before_longest_static_px",
    ]
    rangos_combo = {}
    for campo in combo_campos:
        valores_g = [
            float(f[campo]) for f in fantasmas if f.get(campo) is not None
        ]
        if valores_g:
            rangos_combo[campo] = (min(valores_g), max(valores_g))

    def _dentro_combo(f):
        return all(
            f.get(campo) is not None
            and rangos_combo[campo][0] <= float(f[campo]) <= rangos_combo[campo][1]
            for campo in rangos_combo
        )

    combo = {
        "descripcion": (
            "Tracks dentro de los rangos fantasma observados a la vez en "
            "longest_static_fraction, estab_standing_fraction y "
            "path_before_longest_static_px (rangos verbatim, sin ajuste)."
        ),
        "rangos_fantasma": {
            k: {"min": v[0], "max": v[1]} for k, v in rangos_combo.items()
        },
        "n_primarios_fallen_en_combo": sum(1 for f in primarios if _dentro_combo(f)),
        "contraejemplos_primarios": sorted(
            _etiqueta_track(str(f.get("event_id")), f.get("track_id"))
            for f in primarios
            if _dentro_combo(f)
        ),
        "n_secundarios_multi_en_combo": sum(
            1 for f in secundarios if _dentro_combo(f)
        ),
        "contraejemplos_secundarios": sorted(
            _etiqueta_track(str(f.get("event_id")), f.get("track_id"))
            for f in secundarios
            if _dentro_combo(f)
        ),
        "n_fantasmas_en_combo": sum(1 for f in fantasmas if _dentro_combo(f)),
    }
    return {"tabla_por_feature": tabla, "combinacion_descriptiva": combo}


# --------------------------------------------------------------------------
# Cache scan and replay
# --------------------------------------------------------------------------

def escanear_cache(cache_dir: Path) -> list[dict[str, Any]]:
    """Read-only scan: per-event multi-detection fraction (>=2 detections)."""
    conteos = []
    for ruta in sorted(cache_dir.rglob("*.jsonl")):
        event_id = ruta.stem
        dataset = None
        label = None
        n_frames = 0
        n_multi = 0
        with ruta.open(encoding="utf-8") as fh:
            for linea in fh:
                rec = json.loads(linea)
                if rec.get("type") == "header":
                    event_id = str(rec.get("event_id") or event_id)
                    dataset = rec.get("dataset")
                    label = rec.get("label")
                elif rec.get("type") == "frame":
                    n_frames += 1
                    if len(rec.get("detections") or []) >= 2:
                        n_multi += 1
        if n_frames:
            conteos.append(
                {
                    "event_id": event_id,
                    "dataset": dataset,
                    "label": label,
                    "n_frames": n_frames,
                    "n_frames_multidet": n_multi,
                    "fraccion_multidet": n_multi / n_frames,
                }
            )
    return conteos


def indice_cache(cache_root: Path, cache_id: str) -> dict[str, Path]:
    directorio = cache_root / cache_id / "train"
    return {path.stem: path for path in sorted(directorio.rglob("*.jsonl"))}


def trazas_de_evento(ruta: Path, cache_id: str):
    header, frames = _read_event_cache(ruta, cache_id=cache_id, split="train")
    registros = list(trazar_evento(header, frames, crear_motor_prueba))
    filas_frame = [r for r in registros if r["record_kind"] == "frame"]
    filas_track = [r for r in registros if r["record_kind"] == "track"]
    return header, filas_frame, filas_track


def cargar_calibracion(ruta: Path) -> list[dict[str, Any]]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return list(datos["eventos_por_variante"]["actual_60_1.1"])


def main() -> int:
    raiz_cache = ROOT / "artifacts" / "prediction_cache"
    cache_dir = raiz_cache / CACHE_DEFINITIVA_ID / "train"
    ruta_calib = (
        ROOT
        / "experiments"
        / "permanencia"
        / "salidas"
        / "calibracion_definitiva_s24.json"
    )
    ruta_o2 = (
        ROOT
        / "experiments"
        / "s25_motor"
        / "salidas"
        / "o2_diagnostico_definitivo_s24.json"
    )

    conteos = escanear_cache(cache_dir)
    multi = seleccionar_muestra_multideteccion(conteos)
    ids_multi = {str(c["event_id"]) for c in multi}

    eventos_calib = cargar_calibracion(ruta_calib)
    longest_o2 = None
    if ruta_o2.is_file():
        o2 = json.loads(ruta_o2.read_text(encoding="utf-8"))
        longest_o2 = {
            str(e["event_id"]): (e.get("resumen") or {}).get(
                "estabilizado_lying_longest_ns"
            )
            for e in o2.get("eventos", [])
        }
    fallen, info_fallen = seleccionar_fallen_static(eventos_calib, longest_o2)
    ids_fallen = {str(e["event_id"]) for e in fallen}

    le2i = seleccionar_le2i_presunta(
        conteos, ya_seleccionados=ids_multi | ids_fallen
    )
    candidatos_le2i = [
        c
        for c in conteos
        if str(c["event_id"]).startswith("le2i__")
        and ("Office" in str(c["event_id"]) or "Coffee_room" in str(c["event_id"]))
    ]
    max_le2i = (
        max(float(c["fraccion_multidet"]) for c in candidatos_le2i)
        if candidatos_le2i
        else None
    )
    ids_le2i = {str(c["event_id"]) for c in le2i}

    roles_evento: dict[str, list[str]] = defaultdict(list)
    for eid in EVENTOS_FANTASMA_CONOCIDOS:
        roles_evento[eid].append("fantasma_conocido")
    for eid in ids_multi:
        roles_evento[eid].append("muestra_multideteccion")
    for eid in ids_fallen:
        roles_evento[eid].append("control_caida_estatica")
    for eid in ids_le2i:
        roles_evento[eid].append("le2i_presunta_multipersona")

    indice = indice_cache(raiz_cache, CACHE_DEFINITIVA_ID)
    conteo_por_id = {str(c["event_id"]): c for c in conteos}
    eventos_salida = []
    tracks_fantasma: list[dict[str, Any]] = []
    tracks_primario: list[dict[str, Any]] = []
    tracks_secundario: list[dict[str, Any]] = []
    tracks_le2i: list[dict[str, Any]] = []

    for event_id in sorted(roles_evento):
        header, filas_frame, filas_track = trazas_de_evento(
            indice[event_id], CACHE_DEFINITIVA_ID
        )
        feats_por_tid = caracteristicas_evento(filas_track, filas_frame)
        tracks_salida = []
        # Fallback for the fallen-static group: if no track derives as
        # primary-confirming, use confirming tracks and flag it explicitly.
        hay_primario_derivado = any(
            f.get("is_primary_confirming_derived") is True
            for f in feats_por_tid.values()
        )
        for tid in sorted(feats_por_tid):
            f = dict(feats_por_tid[tid])
            f["event_id"] = event_id
            f["dataset"] = str(header.get("dataset") or "unknown")
            f["label"] = str(header.get("label") or "")
            grupos = []
            if tid in TRACKS_FANTASMA_MANUALES.get(event_id, ()):
                grupos.append("fantasma_conocido")
                tracks_fantasma.append(f)
            if event_id in ids_fallen and (
                f.get("is_primary_confirming_derived") is True
                or (
                    not hay_primario_derivado
                    and f.get("is_confirming_track")
                )
            ):
                grupos.append("primario_confirmante_caida_estatica")
                tracks_primario.append(f)
            if (
                event_id in ids_multi
                and not f.get("is_principal_track")
                and "fantasma_conocido" not in grupos
            ):
                grupos.append("secundario_muestra_multideteccion")
                tracks_secundario.append(f)
            if event_id in ids_le2i and not f.get("is_principal_track"):
                grupos.append("secundario_le2i_presunto")
                tracks_le2i.append(f)
            f["grupos"] = grupos
            tracks_salida.append(f)
        eventos_salida.append(
            {
                "event_id": event_id,
                "dataset": str(header.get("dataset") or "unknown"),
                "label": str(header.get("label") or ""),
                "roles_evento": sorted(roles_evento[event_id]),
                "n_frames_evento": len(filas_frame),
                "conteo_scan": conteo_por_id.get(event_id),
                "hay_primario_derivado_en_evento": hay_primario_derivado,
                "tracks": tracks_salida,
            }
        )

    empate_multidet = 0
    if multi:
        corte = float(multi[-1]["fraccion_multidet"])
        empate_multidet = sum(
            1
            for c in conteos
            if float(c["fraccion_multidet"]) == corte
            and str(c["event_id"]) not in EVENTOS_FANTASMA_CONOCIDOS
        )

    agregados = {
        "fantasma_conocido": resumen_grupo(tracks_fantasma),
        "primario_confirmante_caida_estatica": resumen_grupo(tracks_primario),
        "secundario_muestra_multideteccion": resumen_grupo(tracks_secundario),
        "secundario_le2i_presunto": resumen_grupo(tracks_le2i),
    }
    separabilidad = analizar_separabilidad(
        tracks_fantasma, tracks_primario, tracks_secundario
    )
    candidatas = [
        t for t in separabilidad["tabla_por_feature"]
        if t["veredicto"] == "candidata_sin_contraejemplos_en_muestra"
    ]

    salida = {
        "schema_version": 1,
        "tarea": "S25/T40 O3 caracterizacion experimental de fantasmas (sin filtros en el motor)",
        "cache_definitiva_id": CACHE_DEFINITIVA_ID,
        "split": "train",
        "fabrica_motor": "crear_motor_prueba (visor, multi-track) via trazar_evento O1",
        "definiciones": {
            "fuente_de_datos": "Solo filas de traza O1 (presentes); ausencia = sin fila, sin interpolacion.",
            "radio_estatico_px": RADIO_ESTATICO_PX,
            "justificacion_radio": (
                "15 px cubre el jitter de bbox de objetos estaticos (rangos de "
                "centro observados en los fantasmas conocidos: <=13 px en x e y) "
                "y es ~3-10 % de las alturas de bbox tipicas (150-500 px); una "
                "persona que se mueve/cae antes de quedar quieta no lo cumple "
                "en el tramo de movimiento."
            ),
            "longest_static_stretch": (
                "Run maximal de filas presentes con frame_position consecutivos "
                "(la ausencia rompe el run) y rango de centro <=15 px en x e y."
            ),
            "max_centre_speed_px_s_derived": (
                "Derivado del glue: paso de centro entre filas presentes "
                "consecutivas dividido por dt real; nunca de estado privado."
            ),
            "track_principal_evento": (
                "Track mas longevo del evento (max filas presentes; "
                "desempate por menor track_id). Secundario = cualquier otro."
            ),
            "is_primary_confirming_derived": (
                "True solo si el track confirma por primera vez en un frame con "
                "fall_primario_evento=true y es el unico que confirma primero "
                "ahi; None si no confirma o hay ambiguedad; False si confirma "
                "en un frame no primario."
            ),
            "fantasmas_conocidos_manuales": {
                eid: list(tids)
                for eid, tids in TRACKS_FANTASMA_MANUALES.items()
            },
        },
        "seleccion": {
            "fantasmas_conocidos": {
                "regla": (
                    "Eventos indicados en la tarea con tracks fantasma "
                    "identificados manualmente (silla marron / ropa colgada), "
                    "verificados como secundarios frente al track principal."
                ),
                "eventos": list(EVENTOS_FANTASMA_CONOCIDOS),
                "tracks_manuales": {
                    eid: list(tids)
                    for eid, tids in TRACKS_FANTASMA_MANUALES.items()
                },
            },
            "muestra_multideteccion": {
                "regla": (
                    "Fraccion de frames con >=2 detecciones en cache; orden "
                    "-fraccion,event_id; excluidos los 2 conocidos; limite 30."
                ),
                "n_eventos_cache": len(conteos),
                "n_en_este_nivel_de_corte": empate_multidet,
                "fraccion_en_el_corte": (
                    float(multi[-1]["fraccion_multidet"]) if multi else None
                ),
                "eventos": [
                    {
                        "event_id": str(c["event_id"]),
                        "fraccion_multidet": float(c["fraccion_multidet"]),
                        "n_frames": int(c["n_frames"]),
                        "dataset": c.get("dataset"),
                        "label": c.get("label"),
                    }
                    for c in multi
                ],
            },
            "controles_caida_estatica": {
                "regla": (
                    "TP de calibracion_definitiva_s24 (label fall, "
                    "predicho_sombra=true) filtrados por LYING estabilizado "
                    "mas largo >=3 s en el diagnostico O2 (o fallback "
                    "documentado); stride fijo sobre event_ids ordenados; "
                    "limite 20. Su track primario confirmante es el "
                    "contraejemplo real quieto que ninguna regla fantasma "
                    "deberia matar."
                ),
                **info_fallen,
                "eventos": sorted(ids_fallen),
            },
            "le2i_presunta_multipersona": {
                "regla": (
                    "Eventos le2i Office/Coffee_room con >=2 tracks en >=50 % "
                    "de frames; criterio aplicado sobre el escaneo de cache "
                    "(la fraccion >=2 tracks no puede superar la fraccion "
                    ">=2 detecciones). Supuesto, no verdad de terreno."
                ),
                "n_candidatos_office_coffee": len(candidatos_le2i),
                "fraccion_multidet_maxima_candidatos": max_le2i,
                "n_seleccionados": len(le2i),
                "eventos": sorted(ids_le2i),
                "nota": (
                    "Ningun Office/Coffee_room llega a 0,5 en el escaneo "
                    "(maximo indicado arriba), luego ninguno puede llegar a "
                    ">=2 tracks en >=50 % de frames: grupo vacio por "
                    "criterio, no por muestreo."
                ),
            },
        },
        "eventos": eventos_salida,
        "agregados_por_grupo": {
            "conteos_tracks": {
                "fantasma_conocido": len(tracks_fantasma),
                "primario_confirmante_caida_estatica": len(tracks_primario),
                "secundario_muestra_multideteccion": len(tracks_secundario),
                "secundario_le2i_presunto": len(tracks_le2i),
            },
            "mediana_rango": agregados,
        },
        "separabilidad": separabilidad,
        "limitaciones": [
            "Solo 3 tracks fantasma conocidos (2 eventos): cualquier rango observado es fragil; las candidatas son hipotesis con conteo de contraejemplos, no reglas.",
            "La muestra multideteccion esta dominada por empates a fraccion 1.0 (eventos cortos FallVision): el desempate por event_id selecciona los primeros alfabeticos, no una muestra representativa de escenas multipersona.",
            "Los secundarios de la muestra multideteccion no tienen etiqueta de persona/fantasma: son comparacion sin verdad de terreno.",
            "El grupo le2i presunto quedo vacio por criterio (>=50 % inalcanzable en el escaneo le2i); no hay control multipersona le2i en esta caracterizacion.",
            "Los controles caida-estatica salen solo de los TP presentes en el diagnostico O2 (muestra de controles), filtrados a LYING estabilizado >=3 s: sesgo hacia caidas largas ya quietas.",
            "El grupo de primarios caidos tiene 23 tracks en 19 eventos: en eventos largos varios tracks confirman como primarios en frames distintos (fragmentacion/secuencial), no siempre uno por evento.",
            "Identificacion de tracks fantasma manual por evento/track; si cambiara la fabrica del motor, habria que re-verificarla contra las trazas.",
            "IoU y copresencia se calculan desde bboxNow de las trazas; velocidades son derivadas del glue entre filas presentes.",
        ],
    }

    ruta_salida = (
        ROOT / "experiments" / "s25_motor" / "salidas" / "o3_fantasmas_s24.json"
    )
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(
        json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"O3 eventos={len(eventos_salida)} fantasmas={len(tracks_fantasma)} "
        f"fallen_primarios={len(tracks_primario)} "
        f"secundarios_multi={len(tracks_secundario)} le2i={len(tracks_le2i)}"
    )
    print("Fantasmas conocidos (features clave):")
    for f in tracks_fantasma:
        print(
            f"  {f['event_id']}#track={f['track_id']} n={f['n_present']} "
            f"cxr={f['cx_range_px']:.0f} cyr={f['cy_range_px']:.0f} "
            f"path={f['path_total_px']:.0f} path_before_static={f['path_before_longest_static_px']:.0f} "
            f"static_frac={f['longest_static_fraction']:.2f} estab_standing={f['estab_standing_fraction']:.2f} "
            f"detconf={f['det_conf_mean']:.2f} kpconf={(f['kp_conf_mean'] or 0):.2f} "
            f"ever_cand={f['ever_candidate']} confirming={f['is_confirming_track']}"
        )
    print("Medianas por grupo:")
    for grupo, resumen in agregados.items():
        def _m(campo):
            v = resumen[campo]["mediana"]
            return f"{v:.2f}" if isinstance(v, float) else str(v)

        print(
            f"  {grupo}: path={_m('path_total_px')} "
            f"path_before_static={_m('path_before_longest_static_px')} "
            f"cx_range={_m('cx_range_px')} static_frac={_m('longest_static_fraction')} "
            f"estab_standing={_m('estab_standing_fraction')} det_conf={_m('det_conf_mean')}"
        )
    combo = separabilidad["combinacion_descriptiva"]
    print(
        f"Combo descriptivo: fantasmas_en_combo={combo['n_fantasmas_en_combo']} "
        f"contraej_primarios={combo['n_primarios_fallen_en_combo']} "
        f"contraej_secundarios={combo['n_secundarios_multi_en_combo']}"
    )
    print(f"Candidatas sin contraejemplos en muestra: {[c['feature'] for c in candidatas]}")
    print(f"Salida: {ruta_salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
