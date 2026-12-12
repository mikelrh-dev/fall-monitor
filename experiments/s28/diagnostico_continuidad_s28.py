"""S28/F0: diagnóstico de continuidad temporal y tracking bajo C2 y c8.

Streaming de solo lectura de los 670 eventos train de la caché definitiva a
través del glue de trazas de S25 (``trazar_evento``, con las filas
``absent_track`` de la instrumentación S-A) y del motor real del visor, una
vez por configuración: C2 (``configs/visor_prueba.json``, overlay {}) y c8
(conflicto de lados + secuencia de transición, candidata experimental S27).

Para cada evento y configuración se registran marcadores de continuidad
mismo-ID (ausencias, expiraciones con candidato vivo, contadores de
``candidate_outcome``, activaciones, huecos de reaparición, muertes de track
y renacimientos sospechosos, ausencia de detección al final) y se clasifican
los FN en una taxonomía con precedencia explícita. Los FP se agregan aparte.
La confusión recomputada debe igualar las anclas conocidas (C2
352/47/41/212 y c8 357/52/36/207); si no, el script termina con código 1 sin
escribir la salida.

Definiciones (todas derivadas de filas del glue, nunca de estado privado):

* expiración = fila ``absent_track`` con ``candidate_outcome ==
  "track_expirado"`` (snapshot tomado justo antes de borrar el contexto al
  expirar el track en el tracker); ausencia viva = ``"track_ausente"``.
* hueco mismo-ID = reaparición de un track con
  ``glue_frames_since_track_seen`` > 1 (al menos un frame ausente).
* muerte de track = última fila presente antes del último frame del evento.
* renacimiento sospechoso = primer frame de un track nuevo dentro del
  segundo siguiente a la muerte de otro track. Es solo una SOSPECHA de
  reasociación: la identidad de la persona no es demostrable con la caché.
* ausencia final = todos los frames del último 20 % del evento sin
  detecciones raw (``n_detections_raw == 0``).
* los contadores de ``candidate_outcome`` suman filas ``track`` y
  ``absent_track``; las filas ``frame`` no se cuentan porque duplican la
  traza del track primario.

Precedencia de la taxonomía FN (se aplica la primera que ocurra):
EXPIRACION_TRACK_CON_CANDIDATO > RESET_DETECTOR_HUECO >
CADUCADO_O_RECUPERACION > FRAGMENTADO > SIN_DETECCION_FINAL >
OTRO_SIN_MARCADOR_CONTINUIDAD. Los marcadores de pérdida de continuidad
preceden a la ausencia de detección porque un track puede expirar
precisamente cuando YOLO deja de detectar; clasificar primero por ausencia
ocultaría el mecanismo de continuidad (caso NV5 de S26).

BLAS fijado a un hilo (OPENBLAS/OMP/MKL/NUMEXPR_NUM_THREADS=1) antes de
importar nada numérico: el motor de reglas no usa BLAS, pero se fija igual
por disciplina del proyecto. CPU, un proceso, sin bucles ilimitados.

Ejecutar desde la raíz del repo:
    python -B experiments/s28/diagnostico_continuidad_s28.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

SPLIT = "train"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
CACHE_DEFINITIVA_ID = (
    "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
)
RUTA_DIAGNOSTICO_S26 = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "diagnostico_c2_s26.json"
)
RUTA_SALIDA = (
    ROOT / "experiments" / "s28" / "salidas" / "diagnostico_continuidad_s28.json"
)

UMBRAL_GAP_CORTO_NS = 350_000_000
UMBRAL_GAP_LARGO_NS = 750_000_000
FRACCION_FINAL = 0.2
VENTANA_REASOCIACION_NS = 1_000_000_000

OVERLAY_C2: dict[str, Any] = {}
OVERLAY_C8: dict[str, Any] = {
    "posture": {
        "lying_wins_side_conflict": True,
        "lying_conflict_min_trunk_margin": 0.0,
    },
    "fall": {
        "transition_sequence_enabled": True,
        "transition_min_lying_samples": 2,
        "transition_min_lying_span_ns": 0,
    },
}
CONFIGURACIONES: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("C2", OVERLAY_C2),
    ("c8", OVERLAY_C8),
)

ANCLAS: dict[str, dict[str, int]] = {
    "C2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212},
    "c8": {"tp": 357, "fp": 52, "fn": 36, "tn": 207},
}

BUCKETS_FN: tuple[str, ...] = (
    "EXPIRACION_TRACK_CON_CANDIDATO",
    "RESET_DETECTOR_HUECO",
    "CADUCADO_O_RECUPERACION",
    "FRAGMENTADO",
    "SIN_DETECCION_FINAL",
    "OTRO_SIN_MARCADOR_CONTINUIDAD",
)


# ---------------------------------------------------------------------------
# Helpers puros (testeados en tests/test_diagnostico_continuidad_s28.py)
# ---------------------------------------------------------------------------


def huecos_mismo_id(filas_track: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Huecos de reaparición de un mismo track_id en un evento.

    Recorre las filas de track en orden de frame y, para cada reaparición de
    un track ya visto, mide la distancia con ``glue_frames_since_track_seen``
    y el tiempo con ``glue_dt_since_track_last_seen_ns`` (si el glue no los
    aporta, se derivan de ``frame_position``/``timestamp_ns``). Solo cuenta
    como hueco una distancia > 1 (al menos un frame ausente entre vistazos).
    """
    ultima: dict[int, Mapping[str, Any]] = {}
    gaps: list[dict[str, Any]] = []
    for fila in sorted(
        filas_track, key=lambda item: (item["frame_position"], item["track_id"])
    ):
        track_id = int(fila["track_id"])
        previa = ultima.get(track_id)
        if previa is not None:
            distancia = fila.get("glue_frames_since_track_seen")
            if distancia is None:
                distancia = fila["frame_position"] - previa["frame_position"]
            gap_ns = fila.get("glue_dt_since_track_last_seen_ns")
            if gap_ns is None:
                gap_ns = fila["timestamp_ns"] - previa["timestamp_ns"]
            if distancia > 1:
                gaps.append(
                    {
                        "track_id": track_id,
                        "frame_position_previa": previa["frame_position"],
                        "frame_position": fila["frame_position"],
                        "gap_frames": int(distancia),
                        "gap_ns": int(gap_ns),
                    }
                )
        ultima[track_id] = fila
    ns = [gap["gap_ns"] for gap in gaps]
    frames = [gap["gap_frames"] for gap in gaps]
    return {
        "n_reapariciones": len(gaps),
        "max_gap_frames": max(frames, default=None),
        "max_gap_ns": max(ns, default=None),
        "n_gaps_gt_350ms": sum(
            1 for valor in ns if valor > UMBRAL_GAP_CORTO_NS
        ),
        "n_gaps_gt_750ms": sum(
            1 for valor in ns if valor > UMBRAL_GAP_LARGO_NS
        ),
        "gaps": gaps,
    }


def muertes_y_renacimientos(
    filas_track: Sequence[Mapping[str, Any]],
    ultima_posicion: int,
    *,
    ventana_ns: int = VENTANA_REASOCIACION_NS,
) -> dict[str, Any]:
    """Muertes de track y renacimientos sospechosos dentro de ``ventana_ns``.

    Muerte = última fila presente antes de ``ultima_posicion`` (el track no
    vuelve). Un renacimiento es el primer vistazo de otro track dentro de la
    ventana posterior a una muerte. Es solo una sospecha de reasociación:
    la identidad no es demostrable y no se afirma.
    """
    vida: dict[int, dict[str, int]] = {}
    for fila in filas_track:
        track_id = int(fila["track_id"])
        entrada = vida.get(track_id)
        if entrada is None:
            vida[track_id] = {
                "primera_pos": fila["frame_position"],
                "ultima_pos": fila["frame_position"],
                "primera_ts": fila["timestamp_ns"],
                "ultima_ts": fila["timestamp_ns"],
            }
        else:
            if fila["frame_position"] < entrada["primera_pos"]:
                entrada["primera_pos"] = fila["frame_position"]
                entrada["primera_ts"] = fila["timestamp_ns"]
            if fila["frame_position"] > entrada["ultima_pos"]:
                entrada["ultima_pos"] = fila["frame_position"]
                entrada["ultima_ts"] = fila["timestamp_ns"]
    muertes = sorted(
        track_id
        for track_id, entrada in vida.items()
        if entrada["ultima_pos"] < ultima_posicion
    )
    sospechosos: list[dict[str, int]] = []
    for muerto in muertes:
        for renacido, entrada in sorted(vida.items()):
            if renacido == muerto:
                continue
            delta_ns = entrada["primera_ts"] - vida[muerto]["ultima_ts"]
            if 0 <= delta_ns <= ventana_ns:
                sospechosos.append(
                    {"muerto": muerto, "renacido": renacido, "delta_ns": delta_ns}
                )
    return {
        "n_tracks": len(vida),
        "n_muertes": len(muertes),
        "n_renacimientos_sospechosos": len(sospechosos),
        "sospechosos": sorted(
            sospechosos,
            key=lambda item: (item["delta_ns"], item["muerto"], item["renacido"]),
        ),
    }


def resumen_deteccion_final(
    frame_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Ausencia de detección raw al final del evento (proxy, no causal).

    El tramo final es el último 20 % de frames (al menos el último). Hay
    ``sin_deteccion_final`` cuando todos sus frames tienen
    ``n_detections_raw == 0``. ``trailing_det0_frames`` es la racha de ceros
    que termina en el último frame.
    """
    n_frames = len(frame_rows)
    if n_frames == 0:
        return {
            "n_frames_final": 0,
            "n_final_det0": 0,
            "sin_deteccion_final": False,
            "trailing_det0_frames": 0,
            "final_frame_det0": False,
            "tracks_empty_final": None,
        }
    n_final = max(1, math.ceil(n_frames * FRACCION_FINAL))
    finales = frame_rows[-n_final:]
    n_final_det0 = sum(
        1 for fila in finales if fila["n_detections_raw"] == 0
    )
    trailing = 0
    for fila in reversed(frame_rows):
        if fila["n_detections_raw"] == 0:
            trailing += 1
        else:
            break
    return {
        "n_frames_final": n_final,
        "n_final_det0": n_final_det0,
        "sin_deteccion_final": n_final_det0 == n_final,
        "trailing_det0_frames": trailing,
        "final_frame_det0": frame_rows[-1]["n_detections_raw"] == 0,
        "tracks_empty_final": bool(frame_rows[-1]["tracks_empty"]),
    }


def contar_outcomes(filas_traza: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Contadores de ``candidate_outcome`` de filas track y absent_track.

    Las filas frame se ignoran a propósito: su traza primaria duplica la del
    track primario y contarla dos veces inflaría los contadores.
    """
    outcomes: Counter[str] = Counter()
    for fila in filas_traza:
        if fila.get("record_kind") not in ("track", "absent_track"):
            continue
        traza = fila.get("fall_candidate_trace")
        if not traza:
            continue
        outcome = traza.get("candidate_outcome")
        if outcome:
            outcomes[str(outcome)] += 1
    return {
        "outcomes": dict(sorted(outcomes.items())),
        "n_activaciones": outcomes.get("activado", 0),
    }


def _buckets_aplicables(marcadores: Mapping[str, Any]) -> list[str]:
    """Buckets FN que cumplen su condición, en orden de precedencia."""
    outcomes = marcadores.get("outcomes") or {}
    buckets: list[str] = []
    if int(marcadores.get("n_absent_expirado") or 0) > 0:
        buckets.append("EXPIRACION_TRACK_CON_CANDIDATO")
    if outcomes.get("hueco_temporal", 0) > 0:
        buckets.append("RESET_DETECTOR_HUECO")
    if (
        outcomes.get("candidato_caducado", 0) > 0
        or outcomes.get("recuperacion_observada", 0) > 0
    ):
        buckets.append("CADUCADO_O_RECUPERACION")
    if int(marcadores.get("n_activaciones") or 0) >= 3 or bool(
        marcadores.get("fragmentacion_s26")
    ):
        buckets.append("FRAGMENTADO")
    if bool(marcadores.get("sin_deteccion_final")):
        buckets.append("SIN_DETECCION_FINAL")
    return buckets


def clasificar_fn(marcadores: Mapping[str, Any]) -> str:
    """Bucket FN primario con la precedencia documentada del módulo."""
    buckets = _buckets_aplicables(marcadores)
    return buckets[0] if buckets else "OTRO_SIN_MARCADOR_CONTINUIDAD"


def verificar_ancla(
    confusion: Mapping[str, int], esperado: Mapping[str, int]
) -> str | None:
    """None si la confusión coincide con el ancla; si no, el detalle de diffs."""
    diferencias = []
    for clave in ("tp", "fp", "fn", "tn"):
        if clave not in esperado:
            continue
        observado = confusion.get(clave)
        if observado != esperado[clave]:
            diferencias.append(
                f"{clave}: observado={observado} esperado={esperado[clave]}"
            )
    if not diferencias:
        return None
    return "ancla de confusión no coincide: " + "; ".join(diferencias)


def resumen_evento_config(
    filas: Sequence[Mapping[str, Any]],
    label: str,
    *,
    fragmentacion_s26: bool | None = None,
) -> dict[str, Any]:
    """Resumen de continuidad de un evento bajo una configuración.

    ``filas`` son todos los registros del glue para ese evento y
    configuración. ``label`` es la etiqueta de cabecera
    (fall/not_fallen/mixed). ``fragmentacion_s26`` solo se aporta en la
    join de C2 con el diagnóstico S26.
    """
    frame_rows = [f for f in filas if f.get("record_kind") == "frame"]
    track_rows = [f for f in filas if f.get("record_kind") == "track"]
    absent_rows = [f for f in filas if f.get("record_kind") == "absent_track"]

    predicho = any(fila.get("fall_event_ns") is not None for fila in track_rows)
    if label == "mixed":
        clase = "mixed"
    elif label == "fall":
        clase = "TP" if predicho else "FN"
    elif label == "not_fallen":
        clase = "FP" if predicho else "TN"
    else:
        raise ValueError(f"etiqueta de evento no reconocida: {label!r}")

    huecos = huecos_mismo_id(track_rows)
    deteccion = resumen_deteccion_final(frame_rows)
    conteo = contar_outcomes(track_rows + absent_rows)
    n_absent_expirado = sum(
        1
        for fila in absent_rows
        if (fila.get("fall_candidate_trace") or {}).get("candidate_outcome")
        == "track_expirado"
    )
    n_absent_ausente = sum(
        1
        for fila in absent_rows
        if (fila.get("fall_candidate_trace") or {}).get("candidate_outcome")
        == "track_ausente"
    )
    trazas_expiradas = [
        fila.get("fall_candidate_trace") or {}
        for fila in absent_rows
        if (fila.get("fall_candidate_trace") or {}).get("candidate_outcome")
        == "track_expirado"
    ]
    elapsed_expirado = [
        traza["candidate_elapsed_ns"]
        for traza in trazas_expiradas
        if traza.get("candidate_elapsed_ns") is not None
    ]
    ultima_posicion = (
        frame_rows[-1]["frame_position"] if frame_rows else 0
    )
    muertes = muertes_y_renacimientos(track_rows, ultima_posicion)

    marcadores = {
        "n_absent_expirado": n_absent_expirado,
        "outcomes": conteo["outcomes"],
        "n_activaciones": conteo["n_activaciones"],
        "fragmentacion_s26": fragmentacion_s26,
        "sin_deteccion_final": deteccion["sin_deteccion_final"],
    }
    secundarios = _buckets_aplicables(marcadores)
    return {
        "predicho": predicho,
        "clase": clase,
        "n_frames": len(frame_rows),
        "n_track_rows": len(track_rows),
        "n_tracks": len({fila["track_id"] for fila in track_rows}),
        "n_absent_rows": len(absent_rows),
        "n_absent_expirado": n_absent_expirado,
        "n_absent_ausente": n_absent_ausente,
        "expiraciones": {
            "n": len(trazas_expiradas),
            "max_elapsed_ns": max(elapsed_expirado, default=None),
            "n_con_lying_since": sum(
                1
                for traza in trazas_expiradas
                if traza.get("lying_since_ns") is not None
            ),
        },
        "outcomes": conteo["outcomes"],
        "n_activaciones": conteo["n_activaciones"],
        "huecos": {
            "n_reapariciones": huecos["n_reapariciones"],
            "max_gap_frames": huecos["max_gap_frames"],
            "max_gap_ns": huecos["max_gap_ns"],
            "n_gaps_gt_350ms": huecos["n_gaps_gt_350ms"],
            "n_gaps_gt_750ms": huecos["n_gaps_gt_750ms"],
        },
        "muertes": {
            "n_tracks": muertes["n_tracks"],
            "n_muertes": muertes["n_muertes"],
            "n_renacimientos_sospechosos": muertes[
                "n_renacimientos_sospechosos"
            ],
        },
        "deteccion_final": deteccion,
        "sin_deteccion_final": deteccion["sin_deteccion_final"],
        "bucket_fn": clasificar_fn(marcadores) if clase == "FN" else None,
        "buckets_secundarios": secundarios,
    }


# ---------------------------------------------------------------------------
# Streaming de la caché definitiva
# ---------------------------------------------------------------------------


def _fijar_blas_un_hilo() -> None:
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(variable, "1")


def _preparar_sys_path() -> None:
    for candidato in (
        ROOT,
        ROOT / "src",
        ROOT / "scripts",
        ROOT / "experiments" / "s25_motor",
    ):
        if str(candidato) not in sys.path:
            sys.path.insert(0, str(candidato))


def _indice_cache(cache_root: Path, cache_id: str, split: str) -> dict[str, Path]:
    cache_dir = Path(cache_root) / cache_id / split
    return {ruta.stem: ruta for ruta in sorted(cache_dir.rglob("*.jsonl"))}


def _s26_por_evento() -> dict[str, Mapping[str, Any]]:
    diagnostico = json.loads(RUTA_DIAGNOSTICO_S26.read_text(encoding="utf-8"))
    if str(diagnostico.get("cache_definitiva_id")) != CACHE_DEFINITIVA_ID:
        raise ValueError(
            "la caché del diagnóstico S26 no es la caché definitiva esperada"
        )
    return {str(evento["event_id"]): evento for evento in diagnostico["eventos"]}


def _s26_resumen_evento(evento: Mapping[str, Any]) -> dict[str, Any]:
    clasificacion = evento.get("clasificacion_fn") or {}
    resumen = evento.get("resumen") or {}
    causa = clasificacion.get("causa_primaria")
    entrada: dict[str, Any] = {
        "clase_s26": evento.get("clase_s26"),
        "causa_primaria": causa,
        "fragmentacion_probable": bool(
            resumen.get("fragmentacion_probable")
        ),
    }
    if causa == "NO_VERIFICABLE":
        # Campos S26 que permiten leer NV5/NV7 sin re-derivar la causa.
        entrada["candidato_activo_al_final"] = resumen.get(
            "candidato_activo_al_final"
        )
        entrada["track_candidato_desaparecido_antes_del_final"] = resumen.get(
            "track_candidato_desaparecido_antes_del_final"
        )
    return entrada


def recolectar_eventos(
    *,
    cache_root: Path = CACHE_ROOT,
    cache_id: str = CACHE_DEFINITIVA_ID,
    split: str = SPLIT,
) -> list[dict[str, Any]]:
    """Streamea todos los eventos de la caché bajo C2 y c8."""
    _preparar_sys_path()
    from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
    from trazar_cache_tracks import (  # noqa: E402
        motor_con_overlay,
        trazar_evento,
    )

    s26 = _s26_por_evento()
    indice = _indice_cache(cache_root, cache_id, split)
    eventos: list[dict[str, Any]] = []
    total = len(indice)
    for numero, event_id in enumerate(sorted(indice), start=1):
        header, frames = _read_event_cache(
            indice[event_id], cache_id=cache_id, split=split
        )
        s26_evento = s26.get(event_id)
        fragmentacion = (
            None
            if s26_evento is None
            else bool(
                (s26_evento.get("resumen") or {}).get("fragmentacion_probable")
            )
        )
        registro: dict[str, Any] = {
            "event_id": event_id,
            "dataset": str(header.get("dataset") or "unknown"),
            "label": str(header.get("label") or ""),
            "n_frames": len(frames),
            "configs": {},
        }
        for nombre, overlay in CONFIGURACIONES:
            filas = list(
                trazar_evento(
                    header,
                    frames,
                    lambda overlay=overlay: motor_con_overlay(overlay),
                )
            )
            resumen = resumen_evento_config(
                filas,
                registro["label"],
                fragmentacion_s26=(
                    fragmentacion if nombre == "C2" else None
                ),
            )
            if nombre == "C2" and s26_evento is not None:
                resumen["s26"] = _s26_resumen_evento(s26_evento)
            registro["configs"][nombre] = resumen
        eventos.append(registro)
        if numero % 50 == 0 or numero == total:
            print(f"[{numero}/{total}] {event_id}", flush=True)
    return eventos


# ---------------------------------------------------------------------------
# Agregados
# ---------------------------------------------------------------------------


def confusion_por_config(
    eventos: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    _preparar_sys_path()
    from entrega_v2.experimentacion.evaluacion import event_level_metrics

    confusiones: dict[str, dict[str, Any]] = {}
    for nombre, _ in CONFIGURACIONES:
        outcomes = [
            (evento["label"], evento["configs"][nombre]["predicho"])
            for evento in eventos
        ]
        metricas = event_level_metrics(outcomes)
        confusiones[nombre] = {
            clave: metricas[clave]
            for clave in ("tp", "fp", "fn", "tn", "excluded_mixed")
        }
    return confusiones


def _agregar_taxonomia(
    eventos: Sequence[Mapping[str, Any]], config: str
) -> dict[str, Any]:
    taxonomia: dict[str, list[str]] = defaultdict(list)
    for evento in eventos:
        resumen = evento["configs"][config]
        if resumen["clase"] != "FN":
            continue
        taxonomia[resumen["bucket_fn"]].append(evento["event_id"])
    return {
        bucket: {
            "n": len(taxonomia.get(bucket, [])),
            "event_ids": sorted(taxonomia.get(bucket, []))[:20],
            "event_ids_restantes": max(
                0, len(taxonomia.get(bucket, [])) - 20
            ),
        }
        for bucket in BUCKETS_FN
    }


def _crosstab_bucket(
    eventos: Sequence[Mapping[str, Any]],
    config: str,
    clave: str,
    extractor,
) -> dict[str, dict[str, int]]:
    tabla: dict[str, Counter[str]] = defaultdict(Counter)
    for evento in eventos:
        resumen = evento["configs"][config]
        if resumen["clase"] != "FN":
            continue
        valor = extractor(evento, resumen)
        tabla[resumen["bucket_fn"]][str(valor)] += 1
    return {
        bucket: dict(sorted(tabla[bucket].items()))
        for bucket in BUCKETS_FN
        if bucket in tabla
    }


def _causa_s26(evento: Mapping[str, Any], _resumen: Mapping[str, Any]) -> str:
    s26 = (evento["configs"]["C2"] or {}).get("s26") or {}
    return str(s26.get("causa_primaria") or "sin_join_s26")


def _ausencia_final(evento: Mapping[str, Any], resumen: Mapping[str, Any]) -> str:
    return "con_ausencia_final" if resumen["sin_deteccion_final"] else "con_deteccion_final"


def _resumen_fp(
    eventos: Sequence[Mapping[str, Any]], config: str
) -> dict[str, Any]:
    fp = [
        evento
        for evento in eventos
        if evento["configs"][config]["clase"] == "FP"
    ]
    agregado: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    maxima_por_evento: list[tuple[int, str]] = []
    for evento in fp:
        resumen = evento["configs"][config]
        agregado["n_eventos"] += 1
        agregado["n_absent_rows"] += resumen["n_absent_rows"]
        agregado["n_absent_expirado"] += resumen["n_absent_expirado"]
        agregado["n_absent_ausente"] += resumen["n_absent_ausente"]
        agregado["n_activaciones"] += resumen["n_activaciones"]
        agregado["n_muertes"] += resumen["muertes"]["n_muertes"]
        agregado["n_renacimientos_sospechosos"] += resumen["muertes"][
            "n_renacimientos_sospechosos"
        ]
        agregado["n_eventos_con_gap_gt_350ms"] += int(
            resumen["huecos"]["n_gaps_gt_350ms"] > 0
        )
        agregado["n_eventos_con_gap_gt_750ms"] += int(
            resumen["huecos"]["n_gaps_gt_750ms"] > 0
        )
        agregado["n_eventos_sin_deteccion_final"] += int(
            resumen["sin_deteccion_final"]
        )
        outcomes.update(resumen["outcomes"])
        maxima_por_evento.append(
            (
                int(resumen["huecos"]["max_gap_ns"] or 0),
                evento["event_id"],
            )
        )
    return {
        **dict(sorted(agregado.items())),
        "outcomes": dict(sorted(outcomes.items())),
        "top_eventos_por_max_gap_ns": [
            {"event_id": event_id, "max_gap_ns": valor}
            for valor, event_id in sorted(maxima_por_evento, reverse=True)[:5]
            if valor
        ],
    }


def construir_salida(
    eventos: Sequence[Mapping[str, Any]],
    confusiones: Mapping[str, Mapping[str, Any]],
    *,
    cache_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "tarea": (
            "S28/F0: diagnóstico de continuidad temporal y tracking bajo C2 "
            "y c8 sobre la caché definitiva (train, solo lectura)"
        ),
        "cache_definitiva_id": cache_id,
        "split": SPLIT,
        "overlays": {nombre: dict(overlay) for nombre, overlay in CONFIGURACIONES},
        "metadata": {
            "descripcion": (
                "Replay por evento del glue de trazas S25/S-A con el motor "
                "real del visor; marcadores de continuidad mismo-ID y "
                "taxonomía FN con precedencia explícita."
            ),
            "anclas_esperadas": ANCLAS,
            "confusion_recomputada": dict(confusiones),
            "precedencia_buckets_fn": list(BUCKETS_FN),
            "umbrales": {
                "gap_corto_ns": UMBRAL_GAP_CORTO_NS,
                "gap_largo_ns": UMBRAL_GAP_LARGO_NS,
                "fraccion_final": FRACCION_FINAL,
                "ventana_reasociacion_ns": VENTANA_REASOCIACION_NS,
            },
            "definiciones": {
                "expiracion": (
                    "fila absent_track con candidate_outcome track_expirado "
                    "(snapshot antes de borrar el contexto al expirar)"
                ),
                "ausencia_viva": "fila absent_track con track_ausente",
                "hueco_mismo_id": (
                    "reaparición con glue_frames_since_track_seen > 1"
                ),
                "muerte_track": (
                    "última fila presente antes del último frame del evento"
                ),
                "renacimiento_sospechoso": (
                    "primer vistazo de un track nuevo dentro de 1 s tras la "
                    "muerte de otro track; SOSPECHA de reasociación, la "
                    "identidad no es demostrable"
                ),
                "sin_deteccion_final": (
                    "todos los frames del último 20 % con n_detections_raw "
                    "== 0 (proxy de ausencia de detección, no causal)"
                ),
            },
            "fuente_s26": str(RUTA_DIAGNOSTICO_S26.relative_to(ROOT)),
        },
        "confusion_por_config": dict(confusiones),
        "eventos": list(eventos),
        "taxonomia_fn_por_config": {
            nombre: _agregar_taxonomia(eventos, nombre)
            for nombre, _ in CONFIGURACIONES
        },
        "crosstab_c2_fn_bucket_x_causa_s26": _crosstab_bucket(
            eventos, "C2", "causa_s26", _causa_s26
        ),
        "crosstab_fn_bucket_x_sin_deteccion_final": {
            nombre: _crosstab_bucket(
                eventos, nombre, "ausencia_final", _ausencia_final
            )
            for nombre, _ in CONFIGURACIONES
        },
        "fp_resumen_por_config": {
            nombre: _resumen_fp(eventos, nombre)
            for nombre, _ in CONFIGURACIONES
        },
        "limitaciones": [
            "Solo split train de la caché definitiva; sin val/test/holdout.",
            "La ausencia de detección es un proxy por n_detections_raw; no "
            "se separa del fallo de YOLO por causa.",
            "Los renacimientos son sospechas: la identidad de la persona no "
            "es demostrable con la caché y no se afirma reasociación.",
            "La causa S26 es específica de C2; la join no se aplica a c8.",
            "El contador de outcomes suma filas track y absent_track; las "
            "filas frame se excluyen por duplicar la traza primaria.",
        ],
    }


def main(argv: Sequence[str] | None = None) -> int:
    _fijar_blas_un_hilo()
    _preparar_sys_path()
    eventos = recolectar_eventos()
    confusiones = confusion_por_config(eventos)
    errores = []
    for nombre, esperado in ANCLAS.items():
        error = verificar_ancla(confusiones[nombre], esperado)
        if error is not None:
            errores.append(f"{nombre}: {error}")
    if errores:
        print(
            "ANCLA NO COINCIDE; no se escribe la salida:\n  "
            + "\n  ".join(errores),
            file=sys.stderr,
        )
        return 1
    salida = construir_salida(eventos, confusiones, cache_id=CACHE_DEFINITIVA_ID)
    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    RUTA_SALIDA.write_text(
        json.dumps(salida, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    print(f"escrito {RUTA_SALIDA.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
