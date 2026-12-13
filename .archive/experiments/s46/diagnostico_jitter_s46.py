"""S46/F1: offline pose-jitter diagnosis with a pre-registered gate.

Measures frame-to-frame jitter of the hip/shoulder centers on real train
events (read-only definitive cache), applies two candidate filters offline
(EMA alpha=0.3 and One Euro, Casiez et al. CHI 2012) and reports jitter
reduction, induced lag (cross-correlation and synthetic step response) and
the pre-registered gate. Filtered keypoints are NEVER fed back into the
motor: the engine is used only to obtain the primary track identity, exactly
as the S41 harness does (``trazar_evento``, in memory, no JSONL persisted).

Samples (deterministic, ids in the payload):

* ``G1``: trunk20 FN with ``pose_no_fiable_dominante`` (3 events) from
  ``experiments/s41/salidas/clasificacion_s41.json``.
* ``G2``: trunk20 TP (label fall, predicted=1) with ``pose_gaps.n_gaps > 0``,
  stride sample up to 20 of the pool sorted by event_id, from
  ``experiments/s41/salidas/replay_resumenes_s41.json``.
* ``G3``: trunk20 TP with ``pose_gaps.n_gaps == 0``, matched per dataset to
  the G2 sample (round-robin queue per dataset, sorted by event_id), up to 20.

Run from repo root:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    $env:CUDA_VISIBLE_DEVICES=''
    C:\\Users\\mikel\\anaconda3\\envs\\pia-gpu\\python.exe -B experiments/s46/diagnostico_jitter_s46.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.trazar_cache_tracks import (  # noqa: E402
    motor_con_overlay,
    trazar_evento,
)
from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTOS_ESPERADOS = 670

S41_CLASIFICACION = ROOT / "experiments" / "s41" / "salidas" / "clasificacion_s41.json"
S41_RESUMENES = ROOT / "experiments" / "s41" / "salidas" / "replay_resumenes_s41.json"
SALIDA_JSON = ROOT / "experiments" / "s46" / "salidas" / "diagnostico_jitter_s46.json"

LIMITE_MUESTRA = 20

# COCO-17 indices used: shoulders 5-6, hips 11-12 (postura.py:22-26).
HOMBRO_IZQ, HOMBRO_DER = 5, 6
CADERA_IZQ, CADERA_DER = 11, 12

# Overlays copied verbatim from experiments/s29/permanencia_s29.py:35-49
# (same literals as experiments/s41/replay_resumenes_s41.py:82-95).
_C8GAP: dict[str, Any] = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
        "max_gap_ns": 750_000_000,
    },
}
_TRUNK20: dict[str, Any] = {"posture": {"lying_trunk_min_deg": 20}}


def _fusionar(*overlays: Mapping[str, Any]) -> dict[str, Any]:
    """Merge overlays section-wise (same semantics as replay_resumenes_s41.py:98-105)."""
    fusion: dict[str, Any] = {}
    for overlay in overlays:
        for seccion, campos in overlay.items():
            fusion.setdefault(seccion, {}).update(campos)
    return fusion


# G1/G2/G3 are defined under the trunk20_c8gap profile (S41), so the trace
# that selects the primary track uses the same overlay.
PERFIL_TRAZA: dict[str, Any] = _fusionar(_C8GAP, _TRUNK20)

# A pair only exists between consecutive frames of the same track with
# 0 < dt <= DT_MAX_S; absent frames are never filled (declared threshold).
DT_MAX_S = 0.25
# Keypoint confidence split for the "confidence weighting" datum.
CONF_ALTA = 0.5

# Candidate filters (one family in F1, no search).
EMA_ALPHA = 0.3
ONE_EURO_MIN_CUTOFF = 1.0
ONE_EURO_BETA = 0.05
ONE_EURO_D_CUTOFF = 1.0

# Synthetic step response: +0.2 torso units injected in x at the midpoint of
# the quietest segment with >= 8 observed frames; frames to reach 90%.
STEP_TORSO = 0.2
STEP_OBJETIVO = 0.9
STEP_MIN_FRAMES = 8

# Cross-correlation lag search window and minimum overlapping pairs.
LAG_MAX = 5
LAG_MIN_PARES = 4

# Pre-registered gate (odd/tasks/fall-rule-engine-s46.md L1).
GATE_REDUCCION_MIN_PCT = 30.0
GATE_LAG_MAX_FRAMES = 2.0

EPS_TORSO = 1e-6


# -- statistics helpers ----------------------------------------------------


def _r(valor: float | None) -> float | None:
    return None if valor is None else round(valor, 6)


def _med(valores: Iterable[float | None]) -> float | None:
    limpios = [v for v in valores if v is not None]
    return round(statistics.median(limpios), 6) if limpios else None


def _percentil(valores: Sequence[float], q: float) -> float | None:
    """Linear-interpolation percentile (declared method, no numpy)."""
    if not valores:
        return None
    ordenados = sorted(valores)
    if len(ordenados) == 1:
        return ordenados[0]
    pos = (len(ordenados) - 1) * q
    bajo, alto = math.floor(pos), math.ceil(pos)
    if bajo == alto:
        return ordenados[bajo]
    return ordenados[bajo] + (ordenados[alto] - ordenados[bajo]) * (pos - bajo)


def _pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    n = len(a)
    if n < 2:
        return None
    media_a = sum(a) / n
    media_b = sum(b) / n
    da = [v - media_a for v in a]
    db = [v - media_b for v in b]
    var_a = sum(v * v for v in da)
    var_b = sum(v * v for v in db)
    if var_a <= 0.0 or var_b <= 0.0:
        return None
    return sum(x * y for x, y in zip(da, db)) / math.sqrt(var_a * var_b)


# -- geometry ---------------------------------------------------------------


def _centro(kp: Sequence[Sequence[float]], i: int, j: int) -> tuple[float, float]:
    return ((kp[i][0] + kp[j][0]) / 2.0, (kp[i][1] + kp[j][1]) / 2.0)


def _torso(kp: Sequence[Sequence[float]]) -> float | None:
    """Mean of per-side dist(shoulder, hip), averaging available sides.

    Same magnitude the motor's features expose: rasgos_pose.py:107 computes
    torso_length_px = distance(shoulder, hip) per side and motor_sombra.py:398-414
    averages the available sides.
    """
    lados = []
    for hombro, cadera in ((HOMBRO_IZQ, CADERA_IZQ), (HOMBRO_DER, CADERA_DER)):
        s, h = kp[hombro], kp[cadera]
        lados.append(math.hypot(s[0] - h[0], s[1] - h[1]))
    torso = sum(lados) / len(lados)
    return torso if torso > EPS_TORSO else None


def _torso_par(
    kp_prev: Sequence[Sequence[float]], kp_cur: Sequence[Sequence[float]]
) -> tuple[float | None, bool]:
    """Mean torso of the pair or (None, True) when only bbox fallback would apply."""
    a, b = _torso(kp_prev), _torso(kp_cur)
    if a is None or b is None:
        return None, True
    return (a + b) / 2.0, False


def _area_bbox(bbox: Sequence[float]) -> float:
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


_FALL_RANK = {"NORMAL": 0, "CANDIDATE": 1, "CONFIRMED": 2}


# -- filters ----------------------------------------------------------------

Filtro = Callable[[Sequence[float], Sequence[float]], list[float]]


def _ema(valores: Sequence[float], _tiempos: Sequence[float]) -> list[float]:
    """EMA with fixed alpha per observed sample (no dt compensation)."""
    salida = [valores[0]]
    for valor in valores[1:]:
        salida.append(EMA_ALPHA * valor + (1.0 - EMA_ALPHA) * salida[-1])
    return salida


def _alpha_one_euro(cutoff_hz: float, dt_s: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


def _one_euro(valores: Sequence[float], tiempos: Sequence[float]) -> list[float]:
    """Standard One Euro (Casiez, Roussel & Vogel, CHI 2012, algorithm 1).

    alpha(c, dt) = 1 / (1 + tau/dt), tau = 1/(2*pi*c)
    dx_hat = lowpass(dx, alpha(d_cutoff))
    cutoff = min_cutoff + beta * |dx_hat|
    x_hat  = lowpass(x, alpha(cutoff))
    """
    x_hat = valores[0]
    dx_hat = 0.0
    salida = [x_hat]
    for i in range(1, len(valores)):
        dt = tiempos[i] - tiempos[i - 1]
        dx = (valores[i] - valores[i - 1]) / dt
        a_d = _alpha_one_euro(ONE_EURO_D_CUTOFF, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        cutoff = ONE_EURO_MIN_CUTOFF + ONE_EURO_BETA * abs(dx_hat)
        a = _alpha_one_euro(cutoff, dt)
        x_hat = a * valores[i] + (1.0 - a) * x_hat
        salida.append(x_hat)
    return salida


FILTROS: dict[str, Filtro] = {"ema": _ema, "oneeuro": _one_euro}


# -- primary-track observations ---------------------------------------------


def _observaciones_primarias(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    motor_factory,
) -> tuple[list[dict[str, Any]], int, int]:
    """Primary track per frame (motor_sombra.py:236-242 rule) from the trace.

    Primary = max by (fall rank, bbox area); the rule is replicated here with
    a citation because the motor does not expose the selected track id. The
    selected track's candidate trace is compared with the frame record's
    ``fall_primario_candidate_trace`` as an internal control.
    """
    por_frame: dict[int, dict[str, Any]] = {}
    orden: list[int] = []
    for record in trazar_evento(header, frames, motor_factory):
        if record["record_kind"] == "frame":
            pos = record["frame_position"]
            orden.append(pos)
            por_frame[pos] = {"frame": record, "tracks": []}
        elif record["record_kind"] == "track":
            por_frame[record["frame_position"]]["tracks"].append(record)
        # absent_track rows carry no keypoints: ignored by design.

    observaciones = []
    coincidencias = 0
    total = 0
    for pos in orden:
        entrada = por_frame[pos]
        tracks = entrada["tracks"]
        if not tracks:
            continue
        primario = max(
            tracks,
            key=lambda t: (_FALL_RANK.get(t["fall_status"], -1), _area_bbox(t["bbox"])),
        )
        total += 1
        if primario["fall_candidate_trace"] == entrada["frame"]["fall_primario_candidate_trace"]:
            coincidencias += 1
        observaciones.append(
            {
                "t_ns": int(entrada["frame"]["timestamp_ns"]),
                "track_id": int(primario["track_id"]),
                "kp": primario["keypoints"],
                "bbox": primario["bbox"],
                "fall_status": primario["fall_status"],
            }
        )
    return observaciones, coincidencias, total


def _segmentos(observaciones: Sequence[Mapping[str, Any]]) -> tuple[list[list[dict[str, Any]]], Counter[str]]:
    """Contiguous runs of the same track with 0 < dt <= DT_MAX_S.

    A track switch, a non-positive dt or a gap breaks the run; absent frames
    are never filled and the break reason is counted.
    """
    segmentos: list[list[dict[str, Any]]] = []
    roturas: Counter[str] = Counter()
    actual: list[dict[str, Any]] = []
    for obs in observaciones:
        if actual:
            prev = actual[-1]
            dt = (obs["t_ns"] - prev["t_ns"]) / 1e9
            if obs["track_id"] != prev["track_id"]:
                motivo = "cambio_track"
            elif dt <= 0.0:
                motivo = "dt_no_positivo"
            elif dt > DT_MAX_S:
                motivo = "hueco_dt"
            else:
                actual.append(obs)
                continue
            roturas[motivo] += 1
            segmentos.append(actual)
            actual = []
        actual.append(obs)
    if actual:
        segmentos.append(actual)
    return segmentos, roturas


# -- per-series metrics -----------------------------------------------------


def _pares_serie(
    segmentos: Sequence[Sequence[Mapping[str, Any]]], puntos: tuple[int, int]
) -> tuple[list[dict[str, Any]], int]:
    pares = []
    fallback_bbox = 0
    for si, seg in enumerate(segmentos):
        for pi in range(len(seg) - 1):
            prev, cur = seg[pi], seg[pi + 1]
            dt = (cur["t_ns"] - prev["t_ns"]) / 1e9
            torso, usa_bbox = _torso_par(prev["kp"], cur["kp"])
            if usa_bbox or torso is None:
                # Declared fallback: bbox height when torso is unavailable.
                torso = (cur["bbox"][3] - cur["bbox"][1] + prev["bbox"][3] - prev["bbox"][1]) / 2.0
                fallback_bbox += 1
                if torso <= EPS_TORSO:
                    continue
            c0 = _centro(prev["kp"], *puntos)
            c1 = _centro(cur["kp"], *puntos)
            dx = abs(c1[0] - c0[0]) / torso
            dy = abs(c1[1] - c0[1]) / torso
            disp = math.hypot(c1[0] - c0[0], c1[1] - c0[1]) / torso
            conf = min(
                prev["kp"][puntos[0]][2],
                prev["kp"][puntos[1]][2],
                cur["kp"][puntos[0]][2],
                cur["kp"][puntos[1]][2],
            )
            pares.append(
                {
                    "seg": si,
                    "pi": pi,
                    "dt": dt,
                    "torso": torso,
                    "dx": dx,
                    "dy": dy,
                    "disp": disp,
                    "vel": disp / dt,
                    "bucket": "alta" if conf >= CONF_ALTA else "baja",
                }
            )
    return pares, fallback_bbox


def _lag_cc(
    vel_cruda_segs: Sequence[Sequence[float]],
    vel_filtrada_segs: Sequence[Sequence[float]],
) -> int | None:
    """Argmax Pearson correlation over lags -LAG_MAX..LAG_MAX.

    Positive lag means the filtered series trails the raw one (filt[i+lag]
    matches raw[i]); pairs never cross a segment boundary.
    """
    mejor: tuple[int, float] | None = None
    for lag in range(-LAG_MAX, LAG_MAX + 1):
        xs: list[float] = []
        ys: list[float] = []
        for cruda, filtrada in zip(vel_cruda_segs, vel_filtrada_segs):
            for i in range(len(cruda)):
                j = i + lag
                if 0 <= j < len(filtrada):
                    xs.append(cruda[i])
                    ys.append(filtrada[j])
        if len(xs) < LAG_MIN_PARES:
            continue
        r = _pearson(xs, ys)
        if r is None:
            continue
        if mejor is None or r > mejor[1] + 1e-12:
            mejor = (lag, r)
    return None if mejor is None else mejor[0]


def _escalon(
    segmentos: Sequence[Sequence[Mapping[str, Any]]],
    puntos: tuple[int, int],
    filtro: Filtro,
) -> int | None:
    """Frames to reach 90% of a synthetic +0.2-torso step in x.

    The step is injected into a copy of the real series at the midpoint of
    the quietest segment with >= STEP_MIN_FRAMES frames (lowest median raw
    |displacement|, earliest on ties); the response is
    filtered(modified) - filtered(original), measured in observed samples.
    """
    candidatos = [seg for seg in segmentos if len(seg) >= STEP_MIN_FRAMES]
    if not candidatos:
        return None

    def quietud(seg: Sequence[Mapping[str, Any]]) -> float:
        valores = []
        for prev, cur in zip(seg, seg[1:]):
            c0 = _centro(prev["kp"], *puntos)
            c1 = _centro(cur["kp"], *puntos)
            valores.append(math.hypot(c1[0] - c0[0], c1[1] - c0[1]))
        return statistics.median(valores)

    seg = min(candidatos, key=quietud)
    torsos = [t for t in (_torso(o["kp"]) for o in seg) if t is not None]
    if not torsos:
        return None
    paso = STEP_TORSO * statistics.median(torsos)
    xs = [_centro(o["kp"], *puntos)[0] for o in seg]
    ts = [(o["t_ns"] - seg[0]["t_ns"]) / 1e9 for o in seg]
    xs_mod = list(xs)
    medio = len(xs_mod) // 2
    for i in range(medio, len(xs_mod)):
        xs_mod[i] += paso
    xf = filtro(xs, ts)
    xf_mod = filtro(xs_mod, ts)
    for t in range(medio, len(seg)):
        if xf_mod[t] - xf[t] >= STEP_OBJETIVO * paso:
            return t - medio
    return None


def _metricas_serie(
    segmentos: Sequence[Sequence[Mapping[str, Any]]],
    puntos: tuple[int, int],
) -> dict[str, Any]:
    pares, fallback_bbox = _pares_serie(segmentos, puntos)
    por_clave = {(p["seg"], p["pi"]): p for p in pares}
    resultado: dict[str, Any] = {
        "n_pares": len(pares),
        "torso_bbox_fallback": fallback_bbox,
        "dx": {
            "mediana": _med(p["dx"] for p in pares),
            "p90": _r(_percentil([p["dx"] for p in pares], 0.9)),
        },
        "dy": {
            "mediana": _med(p["dy"] for p in pares),
            "p90": _r(_percentil([p["dy"] for p in pares], 0.9)),
        },
        "vel": {
            "mediana": _med(p["vel"] for p in pares),
            "p90": _r(_percentil([p["vel"] for p in pares], 0.9)),
        },
        "disp_mediana": _med(p["disp"] for p in pares),
        "buckets": {
            bucket: {
                "n": sum(1 for p in pares if p["bucket"] == bucket),
                "disp_mediana": _med(p["disp"] for p in pares if p["bucket"] == bucket),
            }
            for bucket in ("alta", "baja")
        },
        "reduccion_pct": {},
        "lag_frames": {},
        "escalon_frames_90": {},
    }

    for nombre, filtro in FILTROS.items():
        disp_filtrada: dict[tuple[int, int], float] = {}
        vel_cruda_segs: list[list[float]] = []
        vel_filtrada_segs: list[list[float]] = []
        for si, seg in enumerate(segmentos):
            xs = [_centro(o["kp"], *puntos)[0] for o in seg]
            ys = [_centro(o["kp"], *puntos)[1] for o in seg]
            ts = [(o["t_ns"] - seg[0]["t_ns"]) / 1e9 for o in seg]
            xf = filtro(xs, ts)
            yf = filtro(ys, ts)
            crudas: list[float] = []
            filtradas: list[float] = []
            for pi in range(len(seg) - 1):
                par = por_clave[(si, pi)]
                disp_f = math.hypot(xf[pi + 1] - xf[pi], yf[pi + 1] - yf[pi]) / par["torso"]
                disp_filtrada[(si, pi)] = disp_f
                crudas.append(par["vel"])
                filtradas.append(disp_f / par["dt"])
            vel_cruda_segs.append(crudas)
            vel_filtrada_segs.append(filtradas)

        antes = [p["disp"] for p in pares]
        despues = [disp_filtrada[(p["seg"], p["pi"])] for p in pares]
        med_antes = statistics.median(antes) if antes else None
        med_despues = statistics.median(despues) if despues else None
        resultado["reduccion_pct"][nombre] = (
            round((med_antes - med_despues) / med_antes * 100.0, 6)
            if med_antes and med_antes > 0.0 and med_despues is not None
            else None
        )
        resultado["lag_frames"][nombre] = _lag_cc(vel_cruda_segs, vel_filtrada_segs)
        resultado["escalon_frames_90"][nombre] = _escalon(segmentos, puntos, filtro)

    return resultado


# -- event processing -------------------------------------------------------


def _procesar_evento(ruta: Path, grupo: str) -> dict[str, Any]:
    header, frames = _read_event_cache(ruta, cache_id=CACHE_ID, split=SPLIT)
    observaciones, coincidencias, total_primario = _observaciones_primarias(
        header, frames, lambda: motor_con_overlay(PERFIL_TRAZA)
    )
    segmentos, roturas = _segmentos(observaciones)
    series = {
        "cadera": _metricas_serie(segmentos, (CADERA_IZQ, CADERA_DER)),
        "hombro": _metricas_serie(segmentos, (HOMBRO_IZQ, HOMBRO_DER)),
    }
    evento: dict[str, Any] = {
        "event_id": str(header["event_id"]),
        "grupo": grupo,
        "dataset": str(header.get("dataset") or "unknown"),
        "label": str(header.get("label") or ""),
        "n_frames": len(frames),
        "n_frames_primario": len(observaciones),
        "roturas_serie": dict(sorted(roturas.items())),
        "match_primario": {
            "coincidencias": coincidencias,
            "total": total_primario,
            "tasa": round(coincidencias / total_primario, 6) if total_primario else None,
        },
        "series": series,
    }
    jitter = [
        series[nombre]["disp_mediana"]
        for nombre in ("cadera", "hombro")
        if series[nombre]["disp_mediana"] is not None
    ]
    evento["jitter_evento"] = _med(jitter)
    for clave, destino in (
        ("reduccion_pct", "reduccion_evento_pct"),
        ("lag_frames", "lag_evento_frames"),
        ("escalon_frames_90", "escalon_evento_frames"),
    ):
        evento[destino] = {
            nombre: _med(series[s][clave][nombre] for s in ("cadera", "hombro"))
            for nombre in FILTROS
        }
    return evento


# -- sampling ---------------------------------------------------------------


def _muestra_g2(pool: Sequence[Mapping[str, Any]], limite: int = LIMITE_MUESTRA) -> tuple[list[str], int]:
    ids = sorted(str(r["event_id"]) for r in pool)
    if len(ids) <= limite:
        return ids, 1
    stride = math.ceil(len(ids) / limite)
    return ids[::stride][:limite], stride


def _muestra_g3(
    g2_ids: Sequence[str],
    pool_g3: Sequence[Mapping[str, Any]],
    dataset_por_id: Mapping[str, str],
    limite: int = LIMITE_MUESTRA,
) -> tuple[list[str], dict[str, int]]:
    """Match each G2 event with the next unused G3 event of its dataset.

    Per-dataset queues are sorted by event_id (round-robin within a dataset);
    a dataset with no remaining G3 event is skipped and counted.
    """
    colas: dict[str, list[str]] = {}
    for registro in sorted(pool_g3, key=lambda r: str(r["event_id"])):
        colas.setdefault(str(registro["dataset"]), []).append(str(registro["event_id"]))
    salida: list[str] = []
    emparejados: Counter[str] = Counter()
    for eid in g2_ids:
        if len(salida) >= limite:
            break
        dataset = dataset_por_id[eid]
        cola = colas.get(dataset)
        if not cola:
            continue
        salida.append(cola.pop(0))
        emparejados[dataset] += 1
    return salida, dict(sorted(emparejados.items()))


# -- payload helpers --------------------------------------------------------


def _entorno() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
    }


def _sha256(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def _med_path(eventos: Sequence[Mapping[str, Any]], *claves: str) -> float | None:
    valores: list[Any] = []
    for evento in eventos:
        valor: Any = evento
        for clave in claves:
            valor = valor.get(clave) if isinstance(valor, dict) else None
            if valor is None:
                break
        if valor is not None:
            valores.append(valor)
    return _med(valores)


def _resumen_serie(eventos: Sequence[Mapping[str, Any]], nombre: str) -> dict[str, Any]:
    return {
        "disp_mediana": _med_path(eventos, "series", nombre, "disp_mediana"),
        "dx_mediana": _med_path(eventos, "series", nombre, "dx", "mediana"),
        "dx_p90": _med_path(eventos, "series", nombre, "dx", "p90"),
        "dy_mediana": _med_path(eventos, "series", nombre, "dy", "mediana"),
        "dy_p90": _med_path(eventos, "series", nombre, "dy", "p90"),
        "vel_mediana": _med_path(eventos, "series", nombre, "vel", "mediana"),
        "vel_p90": _med_path(eventos, "series", nombre, "vel", "p90"),
        "bucket_alta_disp_mediana": _med_path(eventos, "series", nombre, "buckets", "alta", "disp_mediana"),
        "bucket_baja_disp_mediana": _med_path(eventos, "series", nombre, "buckets", "baja", "disp_mediana"),
        "reduccion_ema_pct": _med_path(eventos, "series", nombre, "reduccion_pct", "ema"),
        "reduccion_oneeuro_pct": _med_path(eventos, "series", nombre, "reduccion_pct", "oneeuro"),
        "lag_ema_frames": _med_path(eventos, "series", nombre, "lag_frames", "ema"),
        "lag_oneeuro_frames": _med_path(eventos, "series", nombre, "lag_frames", "oneeuro"),
        "escalon_ema_frames": _med_path(eventos, "series", nombre, "escalon_frames_90", "ema"),
        "escalon_oneeuro_frames": _med_path(eventos, "series", nombre, "escalon_frames_90", "oneeuro"),
    }


def _resumen_grupo(eventos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n_eventos": len(eventos),
        "jitter_evento_mediana": _med_path(eventos, "jitter_evento"),
        "cadera": _resumen_serie(eventos, "cadera"),
        "hombro": _resumen_serie(eventos, "hombro"),
        "reduccion_evento_ema_pct": _med_path(eventos, "reduccion_evento_pct", "ema"),
        "reduccion_evento_oneeuro_pct": _med_path(eventos, "reduccion_evento_pct", "oneeuro"),
        "lag_evento_ema_frames": _med_path(eventos, "lag_evento_frames", "ema"),
        "lag_evento_oneeuro_frames": _med_path(eventos, "lag_evento_frames", "oneeuro"),
        "escalon_evento_ema_frames": _med_path(eventos, "escalon_evento_frames", "ema"),
        "escalon_evento_oneeuro_frames": _med_path(eventos, "escalon_evento_frames", "oneeuro"),
    }


def _tabla_puerta(eventos: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    g12 = [e for e in eventos if e["grupo"] in ("G1", "G2")]
    g3 = [e for e in eventos if e["grupo"] == "G3"]
    jitter_g12 = _med(e["jitter_evento"] for e in g12)
    jitter_g3 = _med(e["jitter_evento"] for e in g3)
    jitter_g12_cadera = _med_path(g12, "series", "cadera", "disp_mediana")
    jitter_g3_cadera = _med_path(g3, "series", "cadera", "disp_mediana")
    jitter_g12_hombro = _med_path(g12, "series", "hombro", "disp_mediana")
    jitter_g3_hombro = _med_path(g3, "series", "hombro", "disp_mediana")

    def _mayor(a: float | None, b: float | None) -> bool | None:
        if a is None or b is None:
            return None
        return a > b

    condiciones: dict[str, Any] = {
        "C3_discriminacion": {
            "definicion": "mediana de jitter_evento(G1∪G2) > mediana jitter_evento(G3)",
            "jitter_g1_g2": jitter_g12,
            "jitter_g3": jitter_g3,
            "pass": _mayor(jitter_g12, jitter_g3),
            "cadera": {"g1_g2": jitter_g12_cadera, "g3": jitter_g3_cadera, "pass": _mayor(jitter_g12_cadera, jitter_g3_cadera)},
            "hombro": {"g1_g2": jitter_g12_hombro, "g3": jitter_g3_hombro, "pass": _mayor(jitter_g12_hombro, jitter_g3_hombro)},
        }
    }
    veredicto: dict[str, bool | None] = {}
    for nombre in FILTROS:
        reduccion = _med(e["reduccion_evento_pct"][nombre] for e in eventos)
        lag = _med(e["lag_evento_frames"][nombre] for e in eventos)
        c1 = None if reduccion is None else reduccion >= GATE_REDUCCION_MIN_PCT
        c2 = None if lag is None else lag <= GATE_LAG_MAX_FRAMES
        condiciones[f"C1_reduccion_{nombre}"] = {
            "definicion": f"reducción de jitter mediana >= {GATE_REDUCCION_MIN_PCT}%",
            "mediana_pct": reduccion,
            "pass": c1,
        }
        condiciones[f"C2_lag_{nombre}"] = {
            "definicion": f"retardo mediano <= {GATE_LAG_MAX_FRAMES} frames (correlación cruzada)",
            "mediana_frames": lag,
            "pass": c2,
        }
        veredicto[nombre] = (
            None
            if c1 is None or c2 is None or condiciones["C3_discriminacion"]["pass"] is None
            else bool(c1 and c2 and condiciones["C3_discriminacion"]["pass"])
        )
    return {
        "pre_registrada": {
            "reduccion_min_pct": GATE_REDUCCION_MIN_PCT,
            "lag_max_frames": GATE_LAG_MAX_FRAMES,
            "discriminacion": "jitter G1∪G2 > jitter G3 (mediana)",
            "fuente": "odd/tasks/fall-rule-engine-s46.md L1",
        },
        "condiciones": condiciones,
        "veredicto_por_filtro": veredicto,
        "nota": (
            "La puerta solo decide si F1b se planifica; F1 no implementa "
            "ninguna variante del motor en ningún caso."
        ),
    }


# -- main -------------------------------------------------------------------


def main() -> int:
    inicio = time.perf_counter()
    cache_dir = CACHE_ROOT / CACHE_ID / SPLIT
    rutas_cache = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas_cache) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {cache_dir} "
            f"y hay {len(rutas_cache)}",
            file=sys.stderr,
        )
        return 1
    indice = {ruta.stem: ruta for ruta in rutas_cache}

    clasificacion = json.loads(S41_CLASIFICACION.read_text(encoding="utf-8"))
    resumenes = json.loads(S41_RESUMENES.read_text(encoding="utf-8"))
    perfil = "trunk20_c8gap"
    g1_ids = sorted(
        clasificacion["fn_causes"]["per_profile"][perfil]["ids"]["pose_no_fiable_dominante"]
    )
    resumenes_perfil = resumenes["resumenes"][perfil]
    tp = [
        r
        for r in resumenes_perfil
        if r["label"] == "fall" and int(r["predicted"]) == 1
    ]
    pool_g2 = [r for r in tp if r["pose_gaps"]["n_gaps"] > 0]
    pool_g3 = [r for r in tp if r["pose_gaps"]["n_gaps"] == 0]
    g2_ids, stride = _muestra_g2(pool_g2)
    dataset_por_id = {str(r["event_id"]): str(r["dataset"]) for r in pool_g2}
    g3_ids, emparejados = _muestra_g3(g2_ids, pool_g3, dataset_por_id)

    grupos = {"G1": g1_ids, "G2": g2_ids, "G3": g3_ids}
    faltantes = [
        eid
        for ids in grupos.values()
        for eid in ids
        if eid not in indice
    ]
    if faltantes:
        print(f"ERROR: eventos sin fichero de caché: {faltantes}", file=sys.stderr)
        return 1

    eventos: list[dict[str, Any]] = []
    tiempos: dict[str, float] = {}
    for grupo, ids in grupos.items():
        t0 = time.perf_counter()
        for eid in ids:
            eventos.append(_procesar_evento(indice[eid], grupo))
        tiempos[grupo] = round(time.perf_counter() - t0, 3)

    medianas = {
        grupo: _resumen_grupo([e for e in eventos if e["grupo"] == grupo])
        for grupo in ("G1", "G2", "G3")
    }
    medianas["global"] = _resumen_grupo(eventos)
    puerta = _tabla_puerta(eventos)
    transcurrido = round(time.perf_counter() - inicio, 3)

    payload: dict[str, Any] = {
        "metadata": {
            "fase": "S46-F1",
            "descripcion": (
                "Diagnóstico offline de jitter de keypoints (cadera/hombros) con "
                "filtros candidatos EMA y One Euro y puerta pre-registrada; sin "
                "variantes del motor."
            ),
            "cache_id": CACHE_ID,
            "cache_split": SPLIT,
            "n_eventos_cache": len(rutas_cache),
            "perfil_traza": {
                "nombre": perfil,
                "overlay": PERFIL_TRAZA,
                "fuente_overlay": "experiments/s29/permanencia_s29.py:35-49 (literales copiados)",
            },
            "keypoints_usados": {
                "campo": (
                    "track record 'keypoints': 17 listas [x, y, confidence] verbatim "
                    "de la detección cacheada"
                ),
                "cadera": {"izquierda": CADERA_IZQ, "derecha": CADERA_DER},
                "hombro": {"izquierdo": HOMBRO_IZQ, "derecho": HOMBRO_DER},
                "fuente_indices": "src/entrega_v2/reglas/postura.py:22-26 (COCO-17)",
                "centro": "media de los dos puntos del lado",
                "confianza_par": "min de las 4 confianzas del par; bucket alta si >= 0.5",
            },
            "torso": {
                "formula": "media de dist(hombro, cadera) por lado",
                "fuente": (
                    "src/entrega_v2/reglas/rasgos_pose.py:107 + "
                    "src/entrega_v2/reglas/motor_sombra.py:398-414"
                ),
                "fallback": "altura media de bbox si el torso no es disponible (contado)",
            },
            "primario": {
                "regla": "max por (rango de fall status, área de bbox) por frame",
                "fuente": "src/entrega_v2/reglas/motor_sombra.py:77-81,236-242",
                "control": "candidate trace del track elegido == fall_primario_candidate_trace del frame",
            },
            "dt_max_s": DT_MAX_S,
            "filtros": {
                "ema": {"alpha": EMA_ALPHA, "nota": "alpha fijo por muestra observada, sin compensar dt"},
                "oneeuro": {
                    "min_cutoff": ONE_EURO_MIN_CUTOFF,
                    "beta": ONE_EURO_BETA,
                    "d_cutoff": ONE_EURO_D_CUTOFF,
                    "fuente": "Casiez, Roussel & Vogel, CHI 2012, https://dl.acm.org/doi/abs/10.1145/2207676.2208639",
                    "nota": "x e y filtradas de forma independiente, por segmento (reinicio tras hueco o cambio de track)",
                },
            },
            "lag": {
                "metodo": "correlación de Pearson entre velocidad cruda y filtrada",
                "busqueda_frames": [-LAG_MAX, LAG_MAX],
                "convencion": "lag positivo = la serie filtrada va retrasada respecto a la cruda",
                "min_pares": LAG_MIN_PARES,
            },
            "escalon": {
                "tamano_torso": STEP_TORSO,
                "objetivo": STEP_OBJETIVO,
                "min_frames_segmento": STEP_MIN_FRAMES,
                "procedimiento": (
                    "segmento contiguo más silencioso (menor mediana de |desplazamiento|), "
                    "escalón +0.2 torso en x en su punto medio; respuesta = filtrada(señal+escalón) "
                    "- filtrada(señal); frames observados desde la inyección"
                ),
            },
            "procedencia": {
                "clasificacion_s41": {
                    "ruta": str(S41_CLASIFICACION.relative_to(ROOT)),
                    "sha256": _sha256(S41_CLASIFICACION),
                },
                "resumenes_s41": {
                    "ruta": str(S41_RESUMENES.relative_to(ROOT)),
                    "sha256": _sha256(S41_RESUMENES),
                },
                "script_sha256": _sha256(Path(__file__).resolve()),
            },
            "entorno": _entorno(),
            "limitaciones": [
                "Causas observacionales: G1/G2/G3 se definen por clasificación/replay de S41, no por mecanismo demostrado.",
                "Un solo umbral de confianza (0.5) y un solo par de parámetros por filtro: sin búsqueda.",
                "El lag por correlación cruzada usa la magnitud de velocidad; en tramos de velocidad casi constante puede ser ambiguo.",
                "Los parámetros de One Euro se aplican a coordenadas en píxeles de la imagen original (unidades del cache), con dt en segundos.",
                "Sin relleno de frames ausentes: los tramos cortos o con muchos huecos pueden no tener métricas (None).",
            ],
        },
        "muestras": {
            "G1": {
                "descripcion": "FN trunk20 con pose_no_fiable_dominante",
                "fuente": "clasificacion_s41.json fn_causes.per_profile.trunk20_c8gap.ids.pose_no_fiable_dominante",
                "n": len(g1_ids),
                "ids": g1_ids,
            },
            "G2": {
                "descripcion": "TP trunk20 (label fall, predicted=1) con pose_gaps.n_gaps > 0, stride determinista",
                "fuente": "replay_resumenes_s41.json resumenes.trunk20_c8gap",
                "pool_n": len(pool_g2),
                "stride": stride,
                "n": len(g2_ids),
                "ids": g2_ids,
            },
            "G3": {
                "descripcion": "TP trunk20 con pose_gaps.n_gaps == 0, emparejado por dataset al orden de G2",
                "fuente": "replay_resumenes_s41.json resumenes.trunk20_c8gap",
                "pool_n": len(pool_g3),
                "emparejados_por_dataset": emparejados,
                "n": len(g3_ids),
                "ids": g3_ids,
            },
        },
        "eventos": eventos,
        "medianas_grupo": medianas,
        "puerta": puerta,
        "tiempos_s": {
            "por_grupo": tiempos,
            "total": transcurrido,
            "presupuesto": 600.0,
            "dentro_de_presupuesto": transcurrido <= 600.0,
        },
    }

    SALIDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print(f"G1={len(g1_ids)} G2={len(g2_ids)} (pool {len(pool_g2)}, stride {stride}) G3={len(g3_ids)} (pool {len(pool_g3)})")
    for grupo in ("G1", "G2", "G3", "global"):
        resumen = medianas[grupo]
        print(
            f"{grupo:6s} n={resumen['n_eventos']:2d} jitter={resumen['jitter_evento_mediana']} "
            f"red_ema={resumen['reduccion_evento_ema_pct']}% lag_ema={resumen['lag_evento_ema_frames']} "
            f"red_1e={resumen['reduccion_evento_oneeuro_pct']}% lag_1e={resumen['lag_evento_oneeuro_frames']}"
        )
    condiciones = puerta["condiciones"]
    print(
        "puerta C3:", condiciones["C3_discriminacion"]["pass"],
        "| C1 ema:", condiciones["C1_reduccion_ema"]["pass"],
        "C2 ema:", condiciones["C2_lag_ema"]["pass"],
        "| C1 oneeuro:", condiciones["C1_reduccion_oneeuro"]["pass"],
        "C2 oneeuro:", condiciones["C2_lag_oneeuro"]["pass"],
    )
    print("veredicto por filtro:", puerta["veredicto_por_filtro"])
    print(f"tiempo total: {transcurrido}s -> {SALIDA_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
