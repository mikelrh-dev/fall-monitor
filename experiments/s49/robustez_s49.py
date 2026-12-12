"""S49/F1: robustez temporal pareada de C2 y trunk20_c8gap sobre la cache train.

Mide la degradacion de los dos perfiles de reglas ante perturbaciones causales
declaradas sobre los registros de deteccion por frame, ANTES del motor, sin
interpolar ni inventar observaciones y sin tocar la cache (solo lectura) ni
``src/``. Tambien mide permanencia con el gestor existente (O6) sobre los frames
perturbados y una seccion separada de runtime con las fuentes simuladas del
adaptador S37.

Perfiles (mismos overlays que S41 ``replay_resumenes_s41.py``):

* ``c2``: sin overlay; ``configs/visor_prueba.json`` es el ancla C2
  (lying trunk 25 grados, aspect 0.8, min motion window 100 ms).
* ``trunk20_c8gap``: ``_C8GAP`` (permanencia_s29.py:35-46) +
  ``posture.lying_trunk_min_deg=20``.

Puerta de control obligatoria: sin perturbacion, este replay debe reproducir
EXACTO (sobre los 652 eventos binarios):

    c2 352/47/41/212, trunk20_c8gap 363/57/30/202

Si no se reproduce, el script escribe el payload con ``control: MISMATCH`` y
los IDs muestreados, y sale con codigo 2 sin ejecutar perturbaciones.

Perturbaciones (identicas para ambos perfiles; ver
``DEFINICIONES_TRANSFORMACIONES`` y ``ESQUEMA_RNG`` en el payload):

1. ``sub6`` / ``sub4``: rejilla causal de 6/4 FPS con fase en el primer
   timestamp del evento (se conserva el primer frame de cada bucket en orden
   de fichero; nunca se mueve ni se interpola un frame).
2. ``loss10``: se descarta cada frame con probabilidad 0.10 (Bernoulli), RNG
   ``random.Random(0 + event_index)`` por evento, frames en orden de fichero.
3. ``burst``: se eliminan rafagas de 1.0 s con inicios en 5, 15, 25... s desde
   el primer frame del evento (frames con ts en [inicio, inicio+1.0) s).
4. ``delay250``: el motor recibe ts de entrega = ts de captura + 250 ms para
   todos los frames (intervalos preservados; control de cordura).
5. ``jitter100``: ts de entrega = ts de captura + U(-100, +100) ms por frame
   (mismo esquema RNG), y despues orden estable por ts de entrega (empates
   conservan el orden de fichero); si el minimo queda negativo (cache
   relativa: primer ts = 0) se desplaza todo el stream por una constante,
   declarado y preservando intervalos. El motor recibe SOLO el ts de entrega:
   dt y velocidades observadas cambian como se entregan.
6. ``restart_mid``: los frames no se transforman; el motor recibe los frames
   con ts < midpoint en una sesion y una sesion NUEVA (motor y permanencia
   frescos) para ts >= midpoint, con midpoint = primero + (ultimo-primero)//2.
   Convencion declarada: alerta del evento = solo la sesion post-reinicio; si
   la sesion previa habia alertado se guarda como subcampo descriptivo.

La cache train definitiva se abre en solo lectura (nunca val/test/holdout ni
la cache b2c1). Unica escritura: ``experiments/s49/salidas/robustez_s49.json``.

Uso (raiz del repo, CPU 1 hilo, CUDA off)::

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    $env:CUDA_VISIBLE_DEVICES=''
    C:\\Users\\mikel\\anaconda3\\envs\\pia-gpu\\python.exe -B experiments/s49/robustez_s49.py
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from entrega_v2.reglas.evento_caida import FallStatus  # noqa: E402
from evaluar_reglas_cacheadas import (  # noqa: E402
    _detection_from_record,
    _read_event_cache,
)
from experiments.permanencia.calibrar_permanencia import (  # noqa: E402
    _EvaluadorBilateral,
)
from experiments.s25_motor.permanencia_o6 import (  # noqa: E402
    _cargar_conjunto_fijo,
    _gestor_bilateral,
)
from experiments.s25_motor.trazar_cache_tracks import motor_con_overlay  # noqa: E402
from experiments.s37.adaptador_runtime_s37 import (  # noqa: E402
    COTA_CONTEXTOS_FINALES,
    COTA_MOTOR_SESION_LARGA,
    COTA_PERMANENCIA_SESION_LARGA,
    COTA_TOTAL_SESION_LARGA,
    construir_runtime,
    escenario_sesion_larga,
    procesar_escenario,
)
from experiments.s45.medicion_transiciones_s45 import _candidate_instances  # noqa: E402

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTOS_ESPERADOS = 670
N_BINARIOS_ESPERADOS = 652
N_MIXED_ESPERADOS = 18

SALIDA_JSON_DEFAULT = ROOT / "experiments" / "s49" / "salidas" / "robustez_s49.json"

# Overlays copiados literalmente de experiments/s41/replay_resumenes_s41.py.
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
    """Merge overlays section-wise (same semantics as S41/S27)."""
    fusion: dict[str, Any] = {}
    for overlay in overlays:
        for seccion, campos in overlay.items():
            fusion.setdefault(seccion, {}).update(campos)
    return fusion


PERFILES: tuple[tuple[str, dict[str, Any], str], ...] = (
    (
        "c2",
        {},
        "visor config (configs/visor_prueba.json): ancla C2 "
        "(lying trunk 25 grados, bbox aspect 0.8, min motion window 100 ms)",
    ),
    (
        "trunk20_c8gap",
        _fusionar(_C8GAP, _TRUNK20),
        "c8gap (permanencia_s29.py:35-46) + posture.lying_trunk_min_deg=20",
    ),
)

# Control de confusion esperado (TP/FP/FN/TN) sobre los 652 binarios.
ESPERADO: dict[str, dict[str, int]] = {
    "c2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212},
    "trunk20_c8gap": {"tp": 363, "fp": 57, "fn": 30, "tn": 202},
}

# Referencias de permanencia (S29 permanencia_s29.json: ancla_c2 y
# c8gap_trunk20 dan 194/217 fijas y 43 falsas).
FIJO_N_ESPERADO = 217
FIJAS_REFERENCIA = 194
UMBRAL_GUARDA_FIJAS = FIJAS_REFERENCIA - 2  # 192, criterio O6/S29
MAX_FALSAS_ADL = 43

PERTURBACIONES: tuple[str, ...] = (
    "sub6",
    "sub4",
    "loss10",
    "burst",
    "delay250",
    "jitter100",
    "restart_mid",
)
FPS_REJILLA = {"sub6": 6.0, "sub4": 4.0}
PROB_PERDIDA = 0.10
RAFAGA_INICIO_S = 5.0
RAFAGA_PERIODO_S = 10.0
RAFAGA_DURACION_S = 1.0
RETRASO_NS = 250_000_000
JITTER_NS = 100_000_000
SEMILLA_BASE = 0
EVENTOS_DETERMINISMO = 3
# max_gap_s del gestor O6 (_gestor_bilateral: max_gap_s=0.5).
MAX_GAP_PERMANENCIA_NS = 500_000_000


DEFINICIONES_TRANSFORMACIONES: dict[str, str] = {
    "regla_comun": (
        "se transforman los registros de deteccion por frame ANTES del motor; "
        "nunca se interpola ni se rellena; los timestamps de captura se "
        "conservan salvo delay250/jitter100, que declaran que el motor recibe "
        "el timestamp de ENTREGA (el de captura no llega al motor)"
    ),
    "sub6": (
        "rejilla causal 6 FPS: periodo=1e9/6 ns; bucket=floor((ts-primero)/periodo); "
        "se conserva el primer frame de cada bucket en orden de fichero (nunca "
        "se adelanta un frame); fase = primer timestamp del evento"
    ),
    "sub4": "rejilla causal 4 FPS, misma regla que sub6 con periodo=1e9/4 ns",
    "loss10": (
        "Bernoulli(0.10) por frame en orden de fichero: se descarta si "
        "rng.random() < 0.10, con rng = random.Random(0 + event_index) por "
        "evento (semilla fija, reproducible; no se impone un 10% exacto)"
    ),
    "burst": (
        "se eliminan frames con ts en [inicio, inicio+1.0) s para inicios "
        "5, 15, 25... s medidos desde el primer frame del evento "
        "(inicio = 5 + 10*k <= t < inicio+1.0)"
    ),
    "delay250": (
        "ts de entrega = ts de captura + 250 ms para TODOS los frames; los "
        "intervalos se preservan (control de cordura: se esperan las mismas "
        "alertas por evento)"
    ),
    "jitter100": (
        "ts de entrega = ts de captura + U(-100,+100) ms por frame, dibujado "
        "en orden de fichero con el RNG declarado; despues orden ESTABLE por "
        "ts de entrega (empates conservan el orden de fichero); si algun ts "
        "de entrega resulta negativo (la cache es relativa: primer ts = 0) se "
        "desplaza TODO el stream por una constante para que el minimo sea 0 "
        "(preserva intervalos, determinista; nunca se recorta ni se fija a 0); "
        "el motor recibe solo el ts de entrega, asi que dt y velocidades "
        "observadas se perturban como se entregan"
    ),
    "restart_mid": (
        "los frames no se transforman; midpoint = primero + (ultimo-primero)//2; "
        "frames con ts < midpoint en la sesion 1 y sesion NUEVA (motor y "
        "permanencia frescos) para ts >= midpoint; convencion declarada: "
        "alerta del evento = solo sesion post-reinicio; la alerta previa se "
        "guarda como subcampo descriptivo"
    ),
}

ESQUEMA_RNG: dict[str, str] = {
    "event_index": (
        "posicion del evento en el orden determinista "
        "sorted(cache_dir.rglob('*.jsonl'))"
    ),
    "loss10": "random.Random(0 + event_index) por evento; un draw por frame en orden de fichero",
    "jitter100": (
        "random.Random(0 + event_index) por evento; un draw uniforme por "
        "frame en orden de fichero (mismo esquema que loss10, streams "
        "independientes porque cada perturbacion crea su propio RNG)"
    ),
}


# ---------------------------------------------------------------------------
# Transformaciones (sobre copias; la cache nunca se modifica)
# ---------------------------------------------------------------------------


def _copia_con_ts(frame: Mapping[str, Any], timestamp_ns: int) -> dict[str, Any]:
    copia = dict(frame)
    copia["timestamp_ns"] = int(timestamp_ns)
    return copia


def transformar_frames(
    frames: Sequence[Mapping[str, Any]],
    perturbacion: str,
    event_index: int,
) -> list[Mapping[str, Any]]:
    """Return the transformed frame list for ``perturbacion`` (never fills)."""
    if perturbacion == "control" or perturbacion == "restart_mid":
        return list(frames)
    if not frames:
        return []
    primero = int(frames[0]["timestamp_ns"])
    if perturbacion in FPS_REJILLA:
        periodo_ns = 1e9 / FPS_REJILLA[perturbacion]
        ultimo_bucket = -1
        salida: list[Mapping[str, Any]] = []
        for frame in frames:
            bucket = int((int(frame["timestamp_ns"]) - primero) // periodo_ns)
            if bucket > ultimo_bucket:
                salida.append(frame)
                ultimo_bucket = bucket
        return salida
    if perturbacion == "loss10":
        rng = random.Random(SEMILLA_BASE + event_index)
        return [frame for frame in frames if rng.random() >= PROB_PERDIDA]
    if perturbacion == "burst":
        salida = []
        for frame in frames:
            t_s = (int(frame["timestamp_ns"]) - primero) / 1e9
            if t_s < RAFAGA_INICIO_S:
                salida.append(frame)
                continue
            k = int((t_s - RAFAGA_INICIO_S) // RAFAGA_PERIODO_S)
            inicio = RAFAGA_INICIO_S + RAFAGA_PERIODO_S * k
            if not (inicio <= t_s < inicio + RAFAGA_DURACION_S):
                salida.append(frame)
        return salida
    if perturbacion == "delay250":
        return [
            _copia_con_ts(frame, int(frame["timestamp_ns"]) + RETRASO_NS)
            for frame in frames
        ]
    if perturbacion == "jitter100":
        rng = random.Random(SEMILLA_BASE + event_index)
        con_jitter = []
        for posicion, frame in enumerate(frames):
            jitter_ns = rng.uniform(-JITTER_NS, JITTER_NS)
            con_jitter.append(
                (int(round(int(frame["timestamp_ns"]) + jitter_ns)), posicion, frame)
            )
        con_jitter.sort(key=lambda item: (item[0], item[1]))
        # La cache es relativa al inicio del evento (primer ts = 0), asi que el
        # jitter puede dejar ts de entrega negativos, que el motor rechaza
        # (event_ns >= 0). Se desplaza TODO el stream por una constante para
        # que el minimo sea 0: preserva todos los intervalos, es determinista
        # y nunca recorta ni fija un ts a 0.
        minimo = con_jitter[0][0]
        desplazamiento = -minimo if minimo < 0 else 0
        return [
            _copia_con_ts(frame, ts + desplazamiento)
            for ts, _pos, frame in con_jitter
        ]
    raise ValueError(f"perturbacion desconocida: {perturbacion!r}")


# ---------------------------------------------------------------------------
# Replay de un evento (motor + permanencia opcional)
# ---------------------------------------------------------------------------


def _replay_sesion(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    motor_factory,
    gestor,
    *,
    medir_latencia: bool,
) -> dict[str, Any]:
    """Run one fresh motor session over ``frames`` (same order as given).

    Motor updates use ``event_ns=timestamp_ns`` and the event id as session,
    exactly as the S41/S25 glue. Candidate rows are shaped like the S45
    harness rows so ``_candidate_instances`` can be reused. Permanence, when
    given, is the O6 manager fed with the same ``update.tracks``.
    """
    motor = motor_factory()
    event_id = str(header["event_id"])
    predicted = False
    alerta_perm = False
    acreditado_max_ns = 0
    span_por_track: dict[int, list[int]] = {}
    rows: list[dict[str, Any]] = []
    latencias_ns: list[int] = []
    # Verificacion directa de "sin acreditar huecos": cada incremento positivo
    # de credited_ns debe ocurrir entre dos observaciones FLOOR consecutivas
    # con dt <= max_gap (FloorTimer solo abona esa rama,
    # src/entrega_v2/reglas/permanencia.py:262-267; el hueco tolerado nunca se
    # abona, permanencia.py:291-294).
    ultimo_estado: dict[int, str] = {}
    ultimo_acreditado: dict[int, int] = {}
    ultimo_ts: dict[int, int] = {}
    creditos_acreditados = 0
    creditos_a_traves_de_hueco = 0
    max_dt_creditado_ns = 0
    for frame in frames:
        ts = int(frame["timestamp_ns"])
        detecciones = tuple(
            _detection_from_record(record)
            for record in (frame.get("detections") or [])
        )
        if medir_latencia:
            t0 = time.perf_counter_ns()
            update = motor.update(detecciones, event_ns=ts, session_id=event_id)
            latencias_ns.append(time.perf_counter_ns() - t0)
        else:
            update = motor.update(detecciones, event_ns=ts, session_id=event_id)
        if update.fall.event is not None:
            predicted = True
        for track in update.tracks:
            confirmed = (
                track.fall.status is FallStatus.CONFIRMED
                and track.fall.event is not None
            )
            trace = track.fall.candidate_trace
            rows.append(
                {
                    "record_kind": "track",
                    "track_id": track.track_id,
                    "timestamp_ns": ts,
                    "fall_candidate_trace": (
                        asdict(trace) if trace is not None else None
                    ),
                    "raw_posture": (
                        track.raw_posture.posture.value
                        if track.raw_posture is not None
                        else None
                    ),
                    "fall_event_ns": (
                        track.fall.event.event_ns if confirmed else None
                    ),
                }
            )
            if (
                track.raw_posture is not None
                and track.raw_posture.posture.value == "LYING"
            ):
                rango = span_por_track.setdefault(track.track_id, [ts, ts])
                rango[1] = ts
        if gestor is not None:
            resultados = gestor.actualizar(
                update.tracks, event_ns=ts, session_id=event_id
            )
            for track in update.tracks:
                resultado = resultados.get(track.track_id)
                if resultado is None:
                    continue
                acreditado = resultado.actualizacion.credited_ns
                acreditado_max_ns = max(acreditado_max_ns, acreditado)
                if resultado.actualizacion.alert is not None:
                    alerta_perm = True
                track_id = track.track_id
                estado_obs = resultado.observacion.state.value
                if track_id in ultimo_acreditado:
                    incremento = acreditado - ultimo_acreditado[track_id]
                    if incremento > 0:
                        dt = ts - ultimo_ts[track_id]
                        creditos_acreditados += 1
                        max_dt_creditado_ns = max(max_dt_creditado_ns, dt)
                        if not (
                            ultimo_estado[track_id] == "FLOOR"
                            and estado_obs == "FLOOR"
                            and dt <= MAX_GAP_PERMANENCIA_NS
                        ):
                            creditos_a_traves_de_hueco += 1
                ultimo_estado[track_id] = estado_obs
                ultimo_acreditado[track_id] = acreditado
                ultimo_ts[track_id] = ts
    span_lying_ns = max(
        (fin - inicio for inicio, fin in span_por_track.values()), default=0
    )
    return {
        "predicted": predicted,
        "alerta_perm": alerta_perm,
        "acreditado_max_ns": acreditado_max_ns,
        "span_lying_ns": span_lying_ns,
        "creditos_acreditados": creditos_acreditados,
        "creditos_a_traves_de_hueco": creditos_a_traves_de_hueco,
        "max_dt_creditado_ns": max_dt_creditado_ns,
        "rows": rows,
        "n_tracks_distintos": len({row["track_id"] for row in rows}),
        "latencias_ns": latencias_ns,
        "n_frames": len(frames),
    }


def replay_evento(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    motor_factory,
    gestor_factory,
    perturbacion: str,
    *,
    medir_latencia: bool = False,
) -> dict[str, Any]:
    """Replay one event under ``perturbacion`` (restart splits the session)."""
    if perturbacion != "restart_mid" or len(frames) < 2:
        gestor = gestor_factory() if gestor_factory is not None else None
        resultado = _replay_sesion(
            header, frames, motor_factory, gestor, medir_latencia=medir_latencia
        )
        resultado["predicted_pre"] = None
        resultado["alerta_perm_pre"] = None
        resultado["rows_post"] = resultado["rows"]
        resultado["sesiones"] = [
            {
                "acreditado_max_ns": resultado["acreditado_max_ns"],
                "span_lying_ns": resultado["span_lying_ns"],
                "creditos_acreditados": resultado["creditos_acreditados"],
                "creditos_a_traves_de_hueco": resultado[
                    "creditos_a_traves_de_hueco"
                ],
                "max_dt_creditado_ns": resultado["max_dt_creditado_ns"],
            }
        ]
        return resultado

    primero = int(frames[0]["timestamp_ns"])
    ultimo = int(frames[-1]["timestamp_ns"])
    midpoint = primero + (ultimo - primero) // 2
    pre = [frame for frame in frames if int(frame["timestamp_ns"]) < midpoint]
    post = [frame for frame in frames if int(frame["timestamp_ns"]) >= midpoint]
    pre_res = _replay_sesion(
        header,
        pre,
        motor_factory,
        gestor_factory() if gestor_factory is not None else None,
        medir_latencia=medir_latencia,
    )
    post_res = _replay_sesion(
        header,
        post,
        motor_factory,
        gestor_factory() if gestor_factory is not None else None,
        medir_latencia=medir_latencia,
    )
    return {
        "predicted": post_res["predicted"],
        "predicted_pre": pre_res["predicted"],
        "alerta_perm": post_res["alerta_perm"],
        "alerta_perm_pre": pre_res["alerta_perm"],
        "acreditado_max_ns": post_res["acreditado_max_ns"],
        "span_lying_ns": post_res["span_lying_ns"],
        "rows": pre_res["rows"] + post_res["rows"],
        "rows_post": post_res["rows"],
        "n_tracks_distintos": (
            pre_res["n_tracks_distintos"] + post_res["n_tracks_distintos"]
        ),
        "latencias_ns": pre_res["latencias_ns"] + post_res["latencias_ns"],
        "n_frames": pre_res["n_frames"] + post_res["n_frames"],
        "sesiones": [
            {
                "acreditado_max_ns": pre_res["acreditado_max_ns"],
                "span_lying_ns": pre_res["span_lying_ns"],
                "creditos_acreditados": pre_res["creditos_acreditados"],
                "creditos_a_traves_de_hueco": pre_res[
                    "creditos_a_traves_de_hueco"
                ],
                "max_dt_creditado_ns": pre_res["max_dt_creditado_ns"],
            },
            {
                "acreditado_max_ns": post_res["acreditado_max_ns"],
                "span_lying_ns": post_res["span_lying_ns"],
                "creditos_acreditados": post_res["creditos_acreditados"],
                "creditos_a_traves_de_hueco": post_res[
                    "creditos_a_traves_de_hueco"
                ],
                "max_dt_creditado_ns": post_res["max_dt_creditado_ns"],
            },
        ],
    }


# ---------------------------------------------------------------------------
# Duraciones activacion -> confirmacion (metodo S45)
# ---------------------------------------------------------------------------


def _duraciones_evento(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Confirmed-instance durations, reusing the S45 instance method.

    Primary duration = end_ns - start_ns of each confirmed candidate instance
    (exactly ``_duraciones_control`` in s45). Cross-check = fall_event_ns -
    candidate_start_ns from the confirming row (the trace's own fields).
    """
    instancias = _candidate_instances(rows)
    confirmadas = [i for i in instancias if i["end_reason"] == "confirmado"]
    duraciones = [
        (i["end_ns"] - i["start_ns"]) / 1e9
        for i in confirmadas
        if i["start_ns"] is not None
    ]
    fall_event_ns_por_fila = {
        (row["track_id"], row["timestamp_ns"]): row["fall_event_ns"]
        for row in rows
        if row.get("fall_event_ns") is not None
    }
    max_diff = 0.0
    for instancia in confirmadas:
        if instancia["start_ns"] is None:
            continue
        fall_event_ns = fall_event_ns_por_fila.get(
            (instancia["track_id"], instancia["end_ns"])
        )
        if fall_event_ns is None:
            continue
        alterna = (fall_event_ns - instancia["start_ns"]) / 1e9
        clasica = (instancia["end_ns"] - instancia["start_ns"]) / 1e9
        max_diff = max(max_diff, abs(alterna - clasica))
    return {
        "n_instancias": len(instancias),
        "n_confirmadas": len(confirmadas),
        "duraciones_s": duraciones,
        "max_abs_diff_fall_event_vs_end_ns_s": round(max_diff, 9),
    }


def _percentil(valores: Sequence[float], fraccion: float) -> float | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1, int(round(fraccion * (len(ordenados) - 1))))
    return ordenados[indice]


def _resumen_latencias(latencias_ns: Sequence[int]) -> dict[str, Any]:
    if not latencias_ns:
        return {"n": 0}
    ms = [valor / 1e6 for valor in latencias_ns]
    return {
        "n": len(ms),
        "p50_ms": round(_percentil(ms, 0.50), 6),
        "p95_ms": round(_percentil(ms, 0.95), 6),
        "p99_ms": round(_percentil(ms, 0.99), 6),
        "max_ms": round(max(ms), 6),
        "media_ms": round(statistics.fmean(ms), 6),
        "metodo_percentil": "nearest-rank: indice = round(f * (n-1)) sobre valores ordenados",
        "etiqueta": "decision-only, replay (perf_counter_ns alrededor de motor.update)",
    }


# ---------------------------------------------------------------------------
# Agregacion por (perfil, perturbacion)
# ---------------------------------------------------------------------------


def _estado_nuevo() -> dict[str, Any]:
    return {
        "predicted": {},
        "labels": {},
        "perm_alert": {},
        "confusion": Counter(),
        "mixed_predicted": 0,
        "track_rows": 0,
        "tracks_distintos": 0,
        "durations_s": [],
        "duration_crosscheck_max_s": 0.0,
        "acreditado_max_s": {},
        "span_lying_s": {},
        "creditos_acreditados": 0,
        "creditos_a_traves_de_hueco": 0,
        "max_dt_creditado_ns": 0,
        "latencias_ns": [],
        "n_frames_transformados": 0,
    }


def _agregar_evento(
    estado: dict[str, Any],
    event_id: str,
    label: str,
    resultado: Mapping[str, Any],
    duraciones: Mapping[str, Any],
    *,
    medir_latencia: bool,
) -> None:
    predicted = bool(resultado["predicted"])
    estado["predicted"][event_id] = predicted
    estado["labels"][event_id] = label
    estado["perm_alert"][event_id] = bool(resultado["alerta_perm"])
    if label == "mixed":
        estado["mixed_predicted"] += int(predicted)
        estado["confusion"]["mixed"] += 1
    elif label == "fall":
        if predicted:
            estado["confusion"]["tp"] += 1
        else:
            estado["confusion"]["fn"] += 1
    else:
        if predicted:
            estado["confusion"]["fp"] += 1
        else:
            estado["confusion"]["tn"] += 1
    estado["track_rows"] += len(resultado["rows"])
    estado["tracks_distintos"] += resultado["n_tracks_distintos"]
    estado["n_frames_transformados"] += resultado["n_frames"]
    if label == "fall" and predicted:
        estado["durations_s"].extend(duraciones["duraciones_s"])
        estado["duration_crosscheck_max_s"] = max(
            estado["duration_crosscheck_max_s"],
            duraciones["max_abs_diff_fall_event_vs_end_ns_s"],
        )
    estado["acreditado_max_s"][event_id] = resultado["acreditado_max_ns"] / 1e9
    estado["span_lying_s"][event_id] = resultado["span_lying_ns"] / 1e9
    for sesion in resultado["sesiones"]:
        estado["creditos_acreditados"] += sesion["creditos_acreditados"]
        estado["creditos_a_traves_de_hueco"] += sesion[
            "creditos_a_traves_de_hueco"
        ]
        estado["max_dt_creditado_ns"] = max(
            estado["max_dt_creditado_ns"], sesion["max_dt_creditado_ns"]
        )
    if medir_latencia:
        estado["latencias_ns"].extend(resultado["latencias_ns"])


def _delta(actual: Mapping[str, int], control: Mapping[str, int]) -> dict[str, int]:
    return {
        clave: int(actual.get(clave, 0)) - int(control.get(clave, 0))
        for clave in ("tp", "fp", "fn", "tn")
    }


def _cambios(
    actual: Mapping[str, bool],
    control: Mapping[str, bool],
    labels: Mapping[str, str],
) -> dict[str, list[dict[str, Any]]]:
    ganadas = [
        {"event_id": event_id, "label": labels[event_id]}
        for event_id in sorted(actual)
        if actual[event_id] and not control[event_id]
    ]
    perdidas = [
        {"event_id": event_id, "label": labels[event_id]}
        for event_id in sorted(actual)
        if not actual[event_id] and control[event_id]
    ]
    return {"ganadas": ganadas, "perdidas": perdidas}


def _resumen_permanencia(
    estado: Mapping[str, Any],
    control: Mapping[str, Any] | None,
    conjunto_fijo: Sequence[str],
) -> dict[str, Any]:
    fijo = set(conjunto_fijo)
    alertantes = [
        event_id
        for event_id in sorted(fijo)
        if estado["perm_alert"].get(event_id)
    ]
    falsas = [
        event_id
        for event_id, label in estado["labels"].items()
        if label == "not_fallen" and estado["perm_alert"].get(event_id)
    ]
    acreditados = [
        estado["acreditado_max_s"][event_id] for event_id in alertantes
    ]
    resumen: dict[str, Any] = {
        "ejecutada": True,
        "conjunto_fijo_n": len(fijo),
        "alertas_conjunto_fijo": len(alertantes),
        "falsas_alertas_adl": len(falsas),
        "guarda": {
            "umbral_alertas": UMBRAL_GUARDA_FIJAS,
            "referencia_alertas": FIJAS_REFERENCIA,
            "max_falsas": MAX_FALSAS_ADL,
            "pasa": (
                len(alertantes) >= UMBRAL_GUARDA_FIJAS
                and len(falsas) <= MAX_FALSAS_ADL
            ),
        },
        "mediana_acreditado_s_alertantes": (
            round(statistics.median(acreditados), 3) if acreditados else None
        ),
        "creditos_acreditados": estado["creditos_acreditados"],
        "creditos_a_traves_de_hueco": estado["creditos_a_traves_de_hueco"],
        "max_dt_creditado_ns": estado["max_dt_creditado_ns"],
        "sin_acreditar_huecos_verificado": estado["creditos_a_traves_de_hueco"] == 0,
        "sin_acreditar_huecos_evidencia": (
            "cada incremento positivo de credited_ns se comprueba contra las "
            "dos observaciones que lo delimitan: solo se admite si ambas son "
            "FLOOR y dt <= max_gap (500 ms). FloorTimer solo acredita deltas "
            "entre observaciones FLOOR consecutivas "
            "(src/entrega_v2/reglas/permanencia.py:262-267) y nunca abona el "
            "hueco tolerado (permanencia.py:291-294); un hueco mayor que "
            "max_gap reinicia la acumulacion (permanencia.py:172-178)."
        ),
    }
    if control is not None:
        resumen["ganadas_conjunto_fijo"] = sorted(
            set(alertantes) - {e for e in fijo if control["perm_alert"].get(e)}
        )
        resumen["perdidas_conjunto_fijo"] = sorted(
            {e for e in fijo if control["perm_alert"].get(e)} - set(alertantes)
        )
        resumen["delta_alertas_vs_control"] = (
            len(alertantes) - control["n_alertas_fijas"]
        )
        resumen["delta_falsas_vs_control"] = len(falsas) - control["n_falsas"]
    return resumen


# ---------------------------------------------------------------------------
# Runtime simulado (adaptador S37, seccion separada)
# ---------------------------------------------------------------------------


def _pico_tracemalloc_replay(rutas: Sequence[Path]) -> float:
    """Python-heap peak (MB) over a motor+permanence replay of the control."""
    tracemalloc.start()
    motor_factory = lambda: motor_con_overlay({})  # noqa: E731
    try:
        for ruta in rutas:
            header, frames = _read_event_cache(
                ruta, cache_id=CACHE_ID, split=SPLIT
            )
            _replay_sesion(
                header,
                frames,
                motor_factory,
                _gestor_bilateral(_EvaluadorBilateral),
                medir_latencia=False,
            )
        _actual, pico = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return pico / (1024 * 1024)


def seccion_runtime(
    latencias_control: Mapping[str, Sequence[int]],
    rutas: Sequence[Path],
) -> dict[str, Any]:
    """Simulated runtime: S37 long session, contexts, heap and decision latency."""
    inicio = time.perf_counter()
    resultados = procesar_escenario(
        construir_runtime("c2"), escenario_sesion_larga()
    )
    duracion_sesion_larga_s = time.perf_counter() - inicio
    max_motor = max(r.n_contextos_motor for r in resultados)
    max_perm = max(r.n_contextos_permanencia for r in resultados)
    max_total = max(
        r.n_contextos_motor + r.n_contextos_permanencia for r in resultados
    )
    ultimo = resultados[-1]
    alertas_motor = sum(len(r.alertas_motor) for r in resultados)
    alertas_perm = sum(len(r.alertas_permanencia) for r in resultados)

    tracemalloc.start()
    try:
        procesar_escenario(construir_runtime("c2"), escenario_sesion_larga())
        _actual, pico_escenario = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    inicio = time.perf_counter()
    pico_replay_mb = _pico_tracemalloc_replay(rutas)
    duracion_tracemalloc_replay_s = time.perf_counter() - inicio

    return {
        "fuente": (
            "experiments/s37/adaptador_runtime_s37.py reutilizado por import: "
            "motor sombra + permanencia reales sobre detecciones sinteticas "
            "(sin camara, sin modelo, sin cache). Escenario de sesion larga ya "
            "verificado (200 apariciones de 0.5 s, una por segundo, 200 s "
            "simulados + 4 s de silencio final)."
        ),
        "sesion_larga": {
            "fotogramas": len(resultados),
            "duracion_simulada_s": round(len(resultados) * 125_000_000 / 1e9, 3),
            "duracion_pared_s": round(duracion_sesion_larga_s, 4),
            "max_contextos_motor": max_motor,
            "max_contextos_permanencia": max_perm,
            "max_contextos_total": max_total,
            "contextos_finales": {
                "motor": ultimo.n_contextos_motor,
                "permanencia": ultimo.n_contextos_permanencia,
            },
            "cotas_declaradas_s37": {
                "motor": COTA_MOTOR_SESION_LARGA,
                "permanencia": COTA_PERMANENCIA_SESION_LARGA,
                "total": COTA_TOTAL_SESION_LARGA,
                "final": COTA_CONTEXTOS_FINALES,
            },
            "dentro_de_cotas": (
                max_motor <= COTA_MOTOR_SESION_LARGA
                and max_perm <= COTA_PERMANENCIA_SESION_LARGA
                and max_total <= COTA_TOTAL_SESION_LARGA
            ),
            "alertas_motor": alertas_motor,
            "alertas_permanencia": alertas_perm,
        },
        "e2e_simulado": {
            "descripcion": (
                "timestamp sintetico de captura -> decision registrada: "
                f"{len(resultados)} decisiones (update motor) y "
                f"{alertas_motor} alertas de motor, {alertas_perm} de "
                "permanencia. SOLO simulacion: no se mide camara ni inferencia; "
                "las cifras de inferencia son las de S35 "
                "(experiments/s35/salidas/medicion_latencia_s35.json, "
                "motor.C2.decision p99 0.1435 ms sobre 8887 llamadas), aqui "
                "citadas y no re-medidas (nada de YOLO en esta seccion)."
            ),
            "decisiones_registradas": len(resultados),
        },
        "latencia_decision": {
            perfil: _resumen_latencias(list(latencias_control[perfil]))
            for perfil in latencias_control
        },
        "memoria": {
            "tracemalloc_pico_sesion_larga_mb": round(pico_escenario / (1024 * 1024), 4),
            "tracemalloc_pico_replay_control_c2_mb": round(pico_replay_mb, 4),
            "duracion_pasada_tracemalloc_replay_s": round(
                duracion_tracemalloc_replay_s, 3
            ),
            "etiqueta": (
                "tracemalloc mide SOLO heap de Python (no RSS del proceso); "
                "el replay con tracemalloc incluye motor + permanencia."
            ),
        },
    }


# ---------------------------------------------------------------------------
# Entorno y payload
# ---------------------------------------------------------------------------


def _entorno() -> dict[str, Any]:
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "worker_model": "SubQ Savant 1.4 Free",
    }


def _escribir_payload(payload: Mapping[str, Any], salida: Path) -> None:
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def _autocheck_determinismo(
    frames_por_evento: Mapping[int, Sequence[Mapping[str, Any]]]
) -> dict[str, Any]:
    """Rerun every RNG/grid transform on 3 events: identical kept timestamps."""
    resultado: dict[str, Any] = {}
    for perturbacion in ("sub6", "sub4", "loss10", "burst", "jitter100"):
        ok = True
        detalle = {}
        for event_index, frames in frames_por_evento.items():
            primera = [
                int(frame["timestamp_ns"])
                for frame in transformar_frames(
                    frames, perturbacion, event_index
                )
            ]
            segunda = [
                int(frame["timestamp_ns"])
                for frame in transformar_frames(
                    frames, perturbacion, event_index
                )
            ]
            igual = primera == segunda
            ok = ok and igual
            detalle[str(event_index)] = {
                "n_frames_kept": len(primera),
                "identico": igual,
            }
        resultado[perturbacion] = {"ok": ok, "eventos": detalle}
    return resultado


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S49/F1: robustez temporal pareada (perturbaciones declaradas) de "
            "C2 y trunk20_c8gap sobre la cache train, mas runtime simulado S37."
        )
    )
    parser.add_argument("--salida", type=Path, default=SALIDA_JSON_DEFAULT)
    args = parser.parse_args(argv)

    cache_dir = CACHE_ROOT / CACHE_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {cache_dir} "
            f"y hay {len(rutas)}",
            file=sys.stderr,
        )
        return 1
    conjunto_fijo, hash_conjunto_fijo = _cargar_conjunto_fijo()
    if len(conjunto_fijo) != FIJO_N_ESPERADO:
        print(
            f"ERROR: conjunto fijo de permanencia con {len(conjunto_fijo)} ids, "
            f"se esperaban {FIJO_N_ESPERADO}",
            file=sys.stderr,
        )
        return 1

    inicio_total = time.perf_counter()
    perfiles = [nombre for nombre, _overlay, _descripcion in PERFILES]
    perturbaciones_todas = ("control",) + PERTURBACIONES
    estado: dict[tuple[str, str], dict[str, Any]] = {
        (perfil, perturbacion): _estado_nuevo()
        for perfil in perfiles
        for perturbacion in perturbaciones_todas
    }
    frames_por_perturbacion: dict[str, int] = {
        perturbacion: 0 for perturbacion in perturbaciones_todas
    }
    per_event: dict[str, dict[str, Any]] = {perfil: {} for perfil in perfiles}
    restart_pre: dict[str, dict[str, Any]] = {perfil: {} for perfil in perfiles}
    frames_determinismo: dict[int, Sequence[Mapping[str, Any]]] = {}
    tiempos: dict[str, float] = {}

    for event_index, ruta in enumerate(rutas):
        header, frames = _read_event_cache(ruta, cache_id=CACHE_ID, split=SPLIT)
        event_id = str(header["event_id"])
        label = str(header.get("label") or "")
        if event_index < EVENTOS_DETERMINISMO:
            frames_determinismo[event_index] = frames
        for perfil, overlay, _descripcion in PERFILES:
            motor_factory = lambda overlay=overlay: motor_con_overlay(overlay)  # noqa: E731
            fila = per_event[perfil].setdefault(
                event_id, {"label": label, "pred": {}, "perm": {}}
            )
            for perturbacion in perturbaciones_todas:
                clave = (perfil, perturbacion)
                clave_tiempo = f"{perfil}/{perturbacion}"
                t0 = time.perf_counter()
                frames_t = transformar_frames(
                    frames, perturbacion, event_index
                )
                resultado = replay_evento(
                    header,
                    frames_t,
                    motor_factory,
                    lambda: _gestor_bilateral(_EvaluadorBilateral),
                    perturbacion,
                    medir_latencia=(perturbacion == "control"),
                )
                duraciones = _duraciones_evento(resultado["rows_post"])
                _agregar_evento(
                    estado[clave],
                    event_id,
                    label,
                    resultado,
                    duraciones,
                    medir_latencia=(perturbacion == "control"),
                )
                fila["pred"][perturbacion] = int(bool(resultado["predicted"]))
                fila["perm"][perturbacion] = int(bool(resultado["alerta_perm"]))
                if perturbacion == "restart_mid" and resultado["predicted_pre"] is not None:
                    restart_pre[perfil][event_id] = {
                        "predicted_pre": int(bool(resultado["predicted_pre"])),
                        "alerta_perm_pre": int(bool(resultado["alerta_perm_pre"])),
                    }
                if perfil == "c2":
                    frames_por_perturbacion[perturbacion] += resultado["n_frames"]
                tiempos[clave_tiempo] = tiempos.get(clave_tiempo, 0.0) + (
                    time.perf_counter() - t0
                )
        if (event_index + 1) % 100 == 0:
            print(f"  {event_index + 1}/{len(rutas)} eventos")

    # -- puerta de control ---------------------------------------------------
    controles: dict[str, Any] = {}
    control_ok = True
    for perfil in perfiles:
        obtenido = estado[(perfil, "control")]["confusion"]
        esperado = ESPERADO[perfil]
        ok = all(obtenido[k] == v for k, v in esperado.items()) and (
            obtenido["mixed"] == N_MIXED_ESPERADOS
        )
        control_ok = control_ok and ok
        control: dict[str, Any] = {
            "expected": {**esperado, "mixed": N_MIXED_ESPERADOS},
            "obtained": {
                k: obtenido[k] for k in ("tp", "fp", "fn", "tn", "mixed")
            },
            "ok": ok,
        }
        if not ok:
            control["mismatch_ids_sample"] = [
                event_id
                for event_id, label in estado[(perfil, "control")]["labels"].items()
                if (
                    (label == "fall"
                     and not estado[(perfil, "control")]["predicted"][event_id])
                    or (label not in ("fall", "mixed")
                        and estado[(perfil, "control")]["predicted"][event_id])
                )
            ][:20]
        controles[perfil] = control

    n_frames_total = frames_por_perturbacion["control"]
    payload: dict[str, Any] = {
        "metadata": {
            "phase": "S49-F1",
            "description": (
                "Robustez temporal pareada de C2 y trunk20_c8gap ante "
                "perturbaciones causales declaradas sobre la cache train "
                "(solo medicion; sin cambios en src/), mas runtime simulado S37."
            ),
            "cache_id": CACHE_ID,
            "cache_split": SPLIT,
            "n_events": len(rutas),
            "n_binary_events": N_BINARIOS_ESPERADOS,
            "n_mixed_events": N_MIXED_ESPERADOS,
            "n_frames_total": n_frames_total,
            "profiles": {
                nombre: {"overlay": overlay, "description": descripcion}
                for nombre, overlay, descripcion in PERFILES
            },
            "perturbations": list(PERTURBACIONES),
            "control_expected": ESPERADO,
            "transform_definitions": DEFINICIONES_TRANSFORMACIONES,
            "rng_scheme": ESQUEMA_RNG,
            "declarations": [
                "las perturbaciones son identicas para ambos perfiles y se aplican antes del motor",
                "las etiquetas de evento no se tocan",
                "no simula toda la camara real: solo se perturban registros cacheados",
                "delay250/jitter100 declaran que el motor recibe el timestamp de entrega",
                "restart_mid declara alerta = solo sesion post-reinicio",
                "la seccion de runtime es simulada (S37); la inferencia es de S35, citada y no re-medida",
            ],
            "environment": _entorno(),
        },
        "control_gate": {
            "ok": control_ok,
            "per_profile": controles,
            "permanencia_control": {
                perfil: {
                    "alertas_conjunto_fijo": len(
                        [
                            e
                            for e in conjunto_fijo
                            if estado[(perfil, "control")]["perm_alert"].get(e)
                        ]
                    ),
                    "falsas_alertas_adl": len(
                        [
                            e
                            for e, label in estado[(perfil, "control")]["labels"].items()
                            if label == "not_fallen"
                            and estado[(perfil, "control")]["perm_alert"].get(e)
                        ]
                    ),
                    "referencia": {
                        "alertas_conjunto_fijo": FIJAS_REFERENCIA,
                        "falsas_alertas_adl": MAX_FALSAS_ADL,
                    },
                }
                for perfil in perfiles
            },
            "conjunto_fijo_hash": hash_conjunto_fijo,
        },
        "frames_retained": {
            perturbacion: {
                "frames": frames_por_perturbacion[perturbacion],
                "total": n_frames_total,
                "pct": round(
                    100.0 * frames_por_perturbacion[perturbacion] / n_frames_total, 3
                ),
            }
            for perturbacion in perturbaciones_todas
        },
    }
    payload["determinism"] = _autocheck_determinismo(frames_determinismo)

    if not control_ok:
        payload["control"] = "MISMATCH"
        payload["timings_s"] = {k: round(v, 3) for k, v in sorted(tiempos.items())}
        payload["timings_total_s"] = round(time.perf_counter() - inicio_total, 3)
        _escribir_payload(payload, args.salida)
        print(
            "CONTROL MISMATCH: no se ejecutan perturbaciones. "
            f"Payload en {args.salida}",
            file=sys.stderr,
        )
        for perfil, control in controles.items():
            if not control["ok"]:
                print(
                    f"  {perfil}: obtenido {control['obtained']} "
                    f"esperado {control['expected']} "
                    f"ids={control.get('mismatch_ids_sample')}",
                    file=sys.stderr,
                )
        return 2

    payload["control"] = "OK"

    # -- tablas por perfil x perturbacion ------------------------------------
    tabla: dict[str, dict[str, Any]] = {perfil: {} for perfil in perfiles}
    comparativas: dict[str, Any] = {}
    for perfil in perfiles:
        control = estado[(perfil, "control")]
        resumen_control_perm = _resumen_permanencia(
            control, None, conjunto_fijo
        )
        control["n_alertas_fijas"] = resumen_control_perm["alertas_conjunto_fijo"]
        control["n_falsas"] = resumen_control_perm["falsas_alertas_adl"]
        for perturbacion in PERTURBACIONES:
            actual = estado[(perfil, perturbacion)]
            confusion = {
                k: actual["confusion"][k] for k in ("tp", "fp", "fn", "tn")
            }
            duraciones = sorted(actual["durations_s"])
            tabla[perfil][perturbacion] = {
                "confusion": {**confusion, "mixed": actual["confusion"]["mixed"]},
                "delta_vs_control": _delta(actual["confusion"], control["confusion"]),
                "mixed_predicted": actual["mixed_predicted"],
                "changed_predictions": _cambios(
                    actual["predicted"], control["predicted"], actual["labels"]
                ),
                "frames": {
                    "transformados": actual["n_frames_transformados"],
                    "total": n_frames_total,
                    "pct": round(
                        100.0 * actual["n_frames_transformados"] / n_frames_total, 3
                    ),
                },
                "tracks": {
                    "track_rows": actual["track_rows"],
                    "pct_vs_control": round(
                        100.0 * actual["track_rows"] / control["track_rows"], 3
                    )
                    if control["track_rows"]
                    else None,
                    "tracks_distintos": actual["tracks_distintos"],
                    "pct_distintos_vs_control": round(
                        100.0
                        * actual["tracks_distintos"]
                        / control["tracks_distintos"],
                        3,
                    )
                    if control["tracks_distintos"]
                    else None,
                },
                "duraciones_activacion_confirmacion_s": {
                    "n": len(duraciones),
                    "mediana": (
                        round(statistics.median(duraciones), 6)
                        if duraciones
                        else None
                    ),
                    "crosscheck_max_abs_diff_s": round(
                        actual["duration_crosscheck_max_s"], 9
                    ),
                    "metodo": (
                        "instancias confirmadas de _candidate_instances (S45): "
                        "end_ns - start_ns; crosscheck fall_event_ns - "
                        "candidate_start_ns de la fila confirmante"
                    ),
                },
                "permanencia": _resumen_permanencia(
                    actual, control, conjunto_fijo
                ),
                "tiempo_replay_s": round(
                    tiempos.get(f"{perfil}/{perturbacion}", 0.0), 3
                ),
            }
        tabla[perfil]["control"] = {
            "confusion": {
                **{k: control["confusion"][k] for k in ("tp", "fp", "fn", "tn")},
                "mixed": control["confusion"]["mixed"],
            },
            "mixed_predicted": control["mixed_predicted"],
            "frames": {"transformados": n_frames_total, "total": n_frames_total},
            "tracks": {
                "track_rows": control["track_rows"],
                "tracks_distintos": control["tracks_distintos"],
            },
            "duraciones_activacion_confirmacion_s": {
                "n": len(control["durations_s"]),
                "mediana": (
                    round(statistics.median(control["durations_s"]), 6)
                    if control["durations_s"]
                    else None
                ),
                "crosscheck_max_abs_diff_s": round(
                    control["duration_crosscheck_max_s"], 9
                ),
            },
            "permanencia": resumen_control_perm,
            "tiempo_replay_s": round(tiempos.get(f"{perfil}/control", 0.0), 3),
        }

    for perfil in perfiles:
        sub4 = tabla[perfil]["sub4"]
        burst = tabla[perfil]["burst"]
        loss10 = tabla[perfil]["loss10"]
        restart = tabla[perfil]["restart_mid"]
        comparativas[perfil] = {
            "sub4_delta_tp": sub4["delta_vs_control"]["tp"],
            "sub4_delta_fp": sub4["delta_vs_control"]["fp"],
            "burst_delta_tp": burst["delta_vs_control"]["tp"],
            "loss10_delta_tp": loss10["delta_vs_control"]["tp"],
            "burst_menos_loss10_delta_tp": (
                burst["delta_vs_control"]["tp"] - loss10["delta_vs_control"]["tp"]
            ),
            "restart_alertas_perdidas": len(
                restart["changed_predictions"]["perdidas"]
            ),
            "restart_alertas_ganadas": len(
                restart["changed_predictions"]["ganadas"]
            ),
        }
    payload["tables"] = tabla
    payload["comparativas"] = comparativas
    payload["per_event"] = per_event
    payload["restart_pre_alert"] = restart_pre

    # -- runtime (seccion separada) -----------------------------------------
    payload["runtime"] = seccion_runtime(
        {
            perfil: estado[(perfil, "control")]["latencias_ns"]
            for perfil in perfiles
        },
        rutas,
    )

    payload["timings_s"] = {
        clave: round(valor, 3) for clave, valor in sorted(tiempos.items())
    }
    payload["timings_total_s"] = round(time.perf_counter() - inicio_total, 3)
    _escribir_payload(payload, args.salida)

    for perfil in perfiles:
        control = tabla[perfil]["control"]["confusion"]
        print(
            f"{perfil:15s} control TP{control['tp']} FP{control['fp']} "
            f"FN{control['fn']} TN{control['tn']} mixed{control['mixed']}"
        )
        for perturbacion in PERTURBACIONES:
            fila = tabla[perfil][perturbacion]
            delta = fila["delta_vs_control"]
            perm = fila["permanencia"]
            print(
                f"  {perturbacion:11s} TP{fila['confusion']['tp']:3d} "
                f"FP{fila['confusion']['fp']:3d} "
                f"(dTP{delta['tp']:+d} dFP{delta['fp']:+d}) "
                f"perm {perm['alertas_conjunto_fijo']}/{perm['conjunto_fijo_n']} "
                f"falsas {perm['falsas_alertas_adl']} "
                f"ganadas {len(fila['changed_predictions']['ganadas'])} "
                f"perdidas {len(fila['changed_predictions']['perdidas'])}"
            )
    print(
        f"runtime: {payload['runtime']['sesion_larga']['max_contextos_total']} "
        "contextos max (S37), "
        f"p99 decision c2 "
        f"{payload['runtime']['latencia_decision']['c2']['p99_ms']} ms"
    )
    print(f"payload -> {args.salida}")
    print(f"total {payload['timings_total_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
