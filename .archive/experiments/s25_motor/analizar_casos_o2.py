"""O2 (S25/T39): causal diagnosis of the definitive model's errors.

Replays SELECTED train events from the definitive prediction cache through
the O1 trace glue (`trazar_evento` with the default visor multi-track
factory) and classifies each error from TRACE FIELDS ONLY. No private
motor state is read: candidate transitions are the glue's inferred ones,
fragmentation and the descent proxy are glue-derived heuristics and are
labelled as such everywhere they appear.

FN taxonomy (primary cause; precedence A before B before C, D/E by end
state, F only as a secondary flag):

* A_nunca_lying_raw: no track ever raw LYING.
* B_lying_raw_sin_estabilizar: raw LYING exists, stabilized LYING never.
* C_estabilizado_sin_candidato: stabilized LYING exists but fall CANDIDATE
  was never observed primary nor any-track.
* D_candidato_no_confirmado_al_final: candidate observed, never confirmed,
  and the candidate is still active at the event end (or its outcome is
  truncated: candidate track disappears / stabilized LYING still active
  with no observed exit).
* E_candidato_caducado_o_limpiado: candidate observed and exits to NORMAL
  before the end without confirmation, with or without stabilized LYING
  after.
* F_fragmentacion_probable (secondary flag only): candidate observed and a
  derived fragmentation event (same-id return after >750 ms, reappearance
  after a >750 ms zero-track gap, or a candidate track vanishing before
  the end) coincides with the candidate loss. Coincidence, not proof.
* NO_VERIFICABLE: a field needed for the decision is absent from the
  summary/traces (reported as a finding, never invented).

When several episodes fit (an earlier exit plus a candidate still active
at the end), the primary follows the end state (D) and the conflict is
listed under `ambiguedades` for the parent's Playwright visual review.

Controls: deterministic stratified sample of TP/TN (target ~40 each).
Within each class, events are grouped by dataset, the target is split
across datasets proportionally to their size (largest-remainder rounding,
ties by dataset name), and inside each dataset the picks are a fixed
stride over the sorted event_ids: index floor(i * n_dataset / quota).
The recovered FN->TP events are force-added to the TP controls if the
stride missed them (target is approximate) so their transition is flagged
in the per-event list; the worsened TP->FN events are already FN.

Run (from the repo root, CPU, single thread):
    python -B experiments/s25_motor/analizar_casos_o2.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

from experiments.s25_motor.trazar_cache_tracks import trazar_evento  # noqa: E402

CACHE_DEFINITIVA_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_PROVISIONAL_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
VARIANTE_CALIBRACION = "actual_60_1.1"
GAP_FRAGMENTACION_NS = 750_000_000
UMBRAL_CONFIRMACION_NS = 62_500_000

TAXONOMIA_FN = {
    "A_nunca_lying_raw": "Ningún track llega nunca a postura raw LYING en el evento.",
    "B_lying_raw_sin_estabilizar": "Existe raw LYING pero nunca LYING estabilizado.",
    "C_estabilizado_sin_candidato": "Existe LYING estabilizado pero CANDIDATE nunca se observa (ni primario ni any-track).",
    "D_candidato_no_confirmado_al_final": "Candidato observado, nunca confirmado y activo al final (o truncado: track candidato desaparece / LYING estabilizado activo sin salida observada).",
    "E_candidato_caducado_o_limpiado": "Candidato observado que sale a NORMAL antes del final sin confirmar, haya o no LYING estabilizado después.",
    "F_fragmentacion_probable": "Flag secundario derivado: pérdida del candidato coincidente con rotura/hueco >750 ms o desaparición del track candidato. Coincidencia, no causalidad demostrada.",
    "NO_VERIFICABLE": "Falta en las trazas un campo necesario para decidir; no se inventa la causa.",
}


# --------------------------------------------------------------------------
# Selection (deterministic)
# --------------------------------------------------------------------------

def seleccionar_controles(
    eventos: Sequence[Mapping[str, Any]], objetivo: int = 40
) -> list[dict[str, Any]]:
    """Stratified-by-dataset fixed-stride sample over sorted event_ids.

    The target is allocated across datasets proportionally to their size
    (largest-remainder rounding; ties broken by dataset name), then each
    dataset contributes floor(i * n_dataset / quota) picks over its
    event_ids sorted ascending. No randomness anywhere.
    """
    if objetivo <= 0 or not eventos:
        return []
    por_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for evento in eventos:
        por_dataset[str(evento.get("dataset") or "unknown")].append(dict(evento))
    total = len(eventos)
    destino = min(objetivo, total)

    cuotas: dict[str, int] = {}
    restos: list[tuple[float, str]] = []
    asignado = 0
    for dataset, grupo in por_dataset.items():
        ideal = destino * len(grupo) / total
        cuotas[dataset] = math.floor(ideal)
        asignado += cuotas[dataset]
        restos.append((ideal - math.floor(ideal), dataset))
    restos.sort(key=lambda par: (-par[0], par[1]))
    for _fraccion, dataset in restos[: destino - asignado]:
        cuotas[dataset] += 1

    seleccionados: list[dict[str, Any]] = []
    for dataset in sorted(por_dataset):
        grupo = sorted(por_dataset[dataset], key=lambda e: str(e["event_id"]))
        quota = cuotas[dataset]
        if quota <= 0:
            continue
        quota = min(quota, len(grupo))
        for i in range(quota):
            indice = (i * len(grupo)) // quota
            seleccionados.append(grupo[indice])
    seleccionados.sort(key=lambda e: (str(e.get("dataset")), str(e["event_id"])))
    return seleccionados


def construir_seleccion(
    eventos_definitivos: Sequence[Mapping[str, Any]],
    eventos_provisionales: Sequence[Mapping[str, Any]],
    objetivo_controles: int = 40,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """FN/FP completos + controles TP/TN, con transición prov->def flagada.

    Devuelve (seleccionados, transiciones). Cada seleccionado lleva
    `clase_o2` (FN/FP/TP_control/TN_control), `predicho_prov_sombra`,
    `transicion_prov_def`, `es_recuperado_fn_a_tp` (fall: prov False ->
    def True) y `es_empeorado_tp_a_fn` (fall: prov True -> def False).
    Los recuperados se fuerzan dentro de los controles TP si el muestro
    por stride no los capturó (con `muestreo` documentado).
    """
    prov_por_id = {
        str(e["event_id"]): bool(e["predicho_sombra"])
        for e in eventos_provisionales
    }

    def es_recuperado(evento: Mapping[str, Any]) -> bool:
        return (
            evento.get("label") == "fall"
            and prov_por_id.get(str(evento["event_id"])) is False
            and bool(evento["predicho_sombra"]) is True
        )

    def es_empeorado(evento: Mapping[str, Any]) -> bool:
        return (
            evento.get("label") == "fall"
            and prov_por_id.get(str(evento["event_id"])) is True
            and bool(evento["predicho_sombra"]) is False
        )

    fn = [e for e in eventos_definitivos
          if e.get("label") == "fall" and not e["predicho_sombra"]]
    fp = [e for e in eventos_definitivos
          if e.get("label") == "not_fallen" and e["predicho_sombra"]]
    tp = [e for e in eventos_definitivos
          if e.get("label") == "fall" and e["predicho_sombra"]]
    tn = [e for e in eventos_definitivos
          if e.get("label") == "not_fallen" and not e["predicho_sombra"]]

    tp_control = seleccionar_controles(tp, objetivo_controles)
    tn_control = seleccionar_controles(tn, objetivo_controles)
    ids_tp_control = {str(e["event_id"]) for e in tp_control}
    recuperados = sorted(
        str(e["event_id"]) for e in eventos_definitivos if es_recuperado(e)
    )
    tp_por_id = {str(e["event_id"]): e for e in tp}
    forzados_recuperados = [
        dict(tp_por_id[event_id])
        for event_id in recuperados
        if event_id not in ids_tp_control
    ]

    def preparar(evento: Mapping[str, Any], clase: str, muestreo: str) -> dict[str, Any]:
        evento_id = str(evento["event_id"])
        prov = prov_por_id.get(evento_id)
        def_pred = bool(evento["predicho_sombra"])
        return {
            **dict(evento),
            "clase_o2": clase,
            "muestreo": muestreo,
            "predicho_prov_sombra": prov,
            "transicion_prov_def": (
                f"{prov}->{def_pred}" if prov is not None else "sin_dato_provisional"
            ),
            "es_recuperado_fn_a_tp": es_recuperado(evento),
            "es_empeorado_tp_a_fn": es_empeorado(evento),
        }

    seleccionados = (
        [preparar(e, "FN", "todos") for e in sorted(fn, key=lambda x: str(x["event_id"]))]
        + [preparar(e, "FP", "todos") for e in sorted(fp, key=lambda x: str(x["event_id"]))]
        + [preparar(e, "TP_control", "muestreo_estratificado_stride") for e in tp_control]
        + [preparar(e, "TP_control", "recuperado_forzado_para_comparacion")
           for e in forzados_recuperados]
        + [preparar(e, "TN_control", "muestreo_estratificado_stride") for e in tn_control]
    )

    conteo_transiciones: Counter[str] = Counter()
    for evento in eventos_definitivos:
        prov = prov_por_id.get(str(evento["event_id"]))
        clave = f"{evento.get('label')}: prov={prov}->def={bool(evento['predicho_sombra'])}"
        conteo_transiciones[clave] += 1
    transiciones = {
        "recuperados_fn_a_tp": recuperados,
        "empeorados_tp_a_fn": sorted(
            str(e["event_id"]) for e in eventos_definitivos if es_empeorado(e)
        ),
        "conteo_todas": dict(sorted(conteo_transiciones.items())),
        "objetivo_controles_por_clase": objetivo_controles,
        "n_tp_control_muestreados": len(tp_control),
        "n_tp_control_recuperados_forzados": len(forzados_recuperados),
        "n_tn_control_muestreados": len(tn_control),
    }
    return seleccionados, transiciones


# --------------------------------------------------------------------------
# Per-event summary from O1 trace records (trace fields only)
# --------------------------------------------------------------------------

def _es_lying(valor: Any) -> bool:
    return isinstance(valor, str) and valor.upper() == "LYING"


def _estado(valor: Any) -> str:
    return str(valor or "").upper()


def _runs_lying(filas_por_track: Mapping[Any, list[dict[str, Any]]], clave: str):
    """Runs of contiguous present LYING rows per track.

    Contiguous means consecutive present rows of the same track whose
    frame_positions differ by exactly 1; a missing frame or a non-LYING
    row breaks the run.
    """
    runs: list[dict[str, Any]] = []
    for track_id, filas in filas_por_track.items():
        actual: list[dict[str, Any]] = []
        anterior = None
        for fila in filas:
            if _es_lying(fila.get(clave)):
                if actual and anterior is not None and fila["frame_position"] == anterior["frame_position"] + 1:
                    actual.append(fila)
                else:
                    if actual:
                        runs.append(actual)
                    actual = [fila]
            else:
                if actual:
                    runs.append(actual)
                    actual = []
            anterior = fila
        if actual:
            runs.append(actual)
    spans_ns = [
        int(run[-1]["timestamp_ns"]) - int(run[0]["timestamp_ns"]) for run in runs
    ]
    return {
        "runs_frames": sorted((len(run) for run in runs), reverse=True),
        "runs_ns": sorted(spans_ns, reverse=True),
        "total_frames": sum(len(run) for run in runs),
        "n_runs": len(runs),
        "longest_frames": max((len(run) for run in runs), default=0),
        "longest_ns": max(spans_ns, default=0),
        "total_span_ns": sum(spans_ns),
    }


def _kp_stats(filas: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valores: list[float] = []
    for fila in filas:
        for punto in fila.get("keypoints") or []:
            try:
                valores.append(float(punto[2]))
            except (TypeError, ValueError, IndexError):
                continue
    if not valores:
        return {"media": None, "frac_menor_0_5": None, "n_valores": 0}
    return {
        "media": sum(valores) / len(valores),
        "frac_menor_0_5": sum(1 for v in valores if v < 0.5) / len(valores),
        "n_valores": len(valores),
    }


def _hip_y_mid(fila: Mapping[str, Any]) -> float | None:
    geometria = fila.get("geometry") or {}
    hips = []
    for lado in ("left", "right"):
        punto = (geometria.get(lado) or {}).get("hip")
        if punto is None or len(punto) < 2:
            return None
        hips.append(float(punto[1]))
    return sum(hips) / 2.0


def resumen_evento(registros: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarise one event's O1 trace records (frame + track rows).

    Derived glue values are prefixed or named `*_derivado*` where a reader
    could otherwise mistake them for motor state. Keypoint confidence
    stats cover track rows only (detections that never reached a track
    are not in the traces). The descent proxy is, per track,
    (max hip-midpoint y - min hip-midpoint y) / max bbox height of that
    track (and the signed last-minus-first variant for the track with
    the largest range); the event value takes the maximum over tracks.
    """
    frames: list[dict[str, Any]] = []
    tracks: list[dict[str, Any]] = []
    for registro in registros:
        registro = dict(registro)
        kind = registro.get("record_kind")
        if kind == "track" or (kind is None and "track_id" in registro):
            tracks.append(registro)
        elif kind == "frame" or kind is None:
            frames.append(registro)

    frames.sort(key=lambda f: (f.get("frame_position", 0), f.get("timestamp_ns", 0)))
    tracks.sort(key=lambda t: (t.get("frame_position", 0), t.get("timestamp_ns", 0)))

    identidad = (frames[0] if frames else tracks[0]) if (frames or tracks) else {}

    por_track: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for fila in tracks:
        por_track[fila.get("track_id")].append(fila)
    for filas in por_track.values():
        filas.sort(key=lambda t: (t.get("frame_position", 0), t.get("timestamp_ns", 0)))

    posiciones_frame = [f.get("frame_position") for f in frames if f.get("frame_position") is not None]
    ultima_posicion = (
        max(posiciones_frame)
        if posiciones_frame
        else max((t.get("frame_position") for t in tracks), default=None)
    )
    timestamps = [f.get("timestamp_ns") for f in frames if f.get("timestamp_ns") is not None]
    primer_ts = min(timestamps, default=None)
    ultimo_ts = max(timestamps, default=None)

    def _en_ultimo_frame(fila: Mapping[str, Any]) -> bool:
        return ultima_posicion is not None and fila.get("frame_position") == ultima_posicion

    predicho_primario = any(bool(f.get("fall_primario_evento")) for f in frames)
    predicho_any = any(
        _estado(t.get("fall_status")) == "CONFIRMED" or t.get("fall_event_ns") is not None
        for t in tracks
    )
    candidato_primario = any(
        _estado(f.get("fall_primario_status")) == "CANDIDATE" for f in frames
    )
    candidato_any = any(
        _estado(t.get("fall_status")) == "CANDIDATE"
        or t.get("glue_candidate_transition_inferred") == "candidate_entered_inferred"
        for t in tracks
    )
    ultimo_frame = frames[-1] if frames else None
    ultimo_status_primario = _estado(ultimo_frame.get("fall_primario_status")) if ultimo_frame else None
    candidato_activo_final_primario = ultimo_status_primario == "CANDIDATE"
    candidato_activo_final_any = any(
        _en_ultimo_frame(t) and _estado(t.get("fall_status")) == "CANDIDATE" for t in tracks
    )
    candidato_activo_al_final = bool(
        candidato_activo_final_primario or candidato_activo_final_any
    )
    estabilizado_lying_activo_al_final = any(
        _en_ultimo_frame(t) and _es_lying(t.get("stabilized_posture")) for t in tracks
    )

    salidas_any = [
        t for t in tracks
        if t.get("glue_candidate_transition_inferred") == "candidate_exited_inferred"
    ]
    salidas_primario_posiciones: list[int] = []
    anterior_status = None
    for frame in frames:
        status = _estado(frame.get("fall_primario_status"))
        if anterior_status == "CANDIDATE" and status != "CANDIDATE":
            salidas_primario_posiciones.append(frame.get("frame_position"))
        anterior_status = status
    posiciones_salida = sorted(
        {t.get("frame_position") for t in salidas_any if t.get("frame_position") is not None}
        | {p for p in salidas_primario_posiciones if p is not None}
    )
    candidato_salio = any(
        p < ultima_posicion or (p == ultima_posicion and not candidato_activo_al_final)
        for p in posiciones_salida
    ) if ultima_posicion is not None else bool(posiciones_salida)

    track_desaparecido_candidato = False
    for filas in por_track.values():
        ultima = filas[-1]
        if (
            _estado(ultima.get("fall_status")) == "CANDIDATE"
            and ultima_posicion is not None
            and (ultima.get("frame_position") or 0) < ultima_posicion
        ):
            track_desaparecido_candidato = True

    # Derived fragmentation evidence (heuristic; see module docstring).
    n_reaparicion_mismo_id = sum(
        1
        for t in tracks
        if isinstance(t.get("glue_dt_since_track_last_seen_ns"), (int, float))
        and t["glue_dt_since_track_last_seen_ns"] > GAP_FRAGMENTACION_NS
    )
    posiciones_reaparicion = {
        t.get("frame_position")
        for t in tracks
        if isinstance(t.get("glue_dt_since_track_last_seen_ns"), (int, float))
        and t["glue_dt_since_track_last_seen_ns"] > GAP_FRAGMENTACION_NS
    }
    n_huecos_sin_tracks = 0
    ultimo_ts_con_tracks = None
    en_hueco = False
    for frame in frames:
        hay_tracks = bool(frame.get("n_tracks_present"))
        if hay_tracks:
            if en_hueco and ultimo_ts_con_tracks is not None and frame.get("timestamp_ns") is not None:
                if int(frame["timestamp_ns"]) - int(ultimo_ts_con_tracks) > GAP_FRAGMENTACION_NS:
                    n_huecos_sin_tracks += 1
                    posiciones_reaparicion.add(frame.get("frame_position"))
            ultimo_ts_con_tracks = frame.get("timestamp_ns")
            en_hueco = False
        else:
            en_hueco = True
    salida_coincide_hueco = any(
        any(
            rp is not None and p - 1 <= rp <= p + 2
            for rp in posiciones_reaparicion
        )
        for p in posiciones_salida
    )
    fragmentacion_probable = bool(
        (candidato_primario or candidato_any)
        and (track_desaparecido_candidato or salida_coincide_hueco)
    )
    max_frames_desde_visto = max(
        (t["glue_frames_since_track_seen"] for t in tracks
         if isinstance(t.get("glue_frames_since_track_seen"), (int, float))),
        default=None,
    )

    runs_raw = _runs_lying(por_track, "raw_posture")
    runs_estab = _runs_lying(por_track, "stabilized_posture")
    filas_estab_lying = [t for t in tracks if _es_lying(t.get("stabilized_posture"))]
    primer_estab = min(
        filas_estab_lying,
        key=lambda t: (t.get("frame_position", 0), t.get("timestamp_ns", 0)),
        default=None,
    )
    ultimo_estab = max(
        filas_estab_lying,
        key=lambda t: (t.get("frame_position", 0), t.get("timestamp_ns", 0)),
        default=None,
    )
    filas_candidato = [
        t for t in tracks
        if _estado(t.get("fall_status")) == "CANDIDATE"
        or t.get("glue_candidate_transition_inferred") == "candidate_entered_inferred"
    ]
    primer_candidato_pos = min(
        [t.get("frame_position") for t in filas_candidato if t.get("frame_position") is not None]
        + [f.get("frame_position") for f in frames
           if _estado(f.get("fall_primario_status")) == "CANDIDATE"
           and f.get("frame_position") is not None],
        default=None,
    )

    def _alrededor(ancla):
        if ancla is None:
            return {"media": None, "frac_menor_0_5": None, "n_valores": 0, "n_filas_track": 0}
        filas = [t for t in tracks if abs((t.get("frame_position") or 0) - ancla) <= 2]
        stats = _kp_stats(filas)
        return {**stats, "n_filas_track": len(filas)}

    # Confirming-track features (primary confirmation frame when available).
    confirmacion = {
        "confirmacion_track_id": None,
        "confirmacion_criterio": None,
        "confirmacion_posicion": None,
        "confirmacion_timestamp_ns": None,
        "confirmacion_hits": None,
        "confirmacion_edad_track_ns": None,
        "confirmacion_previo_erecto_estabilizado": None,
        "confirmacion_duracion_lying_estabilizado_previa_ns": None,
        "confirmacion_frames_lying_estabilizado_previos": None,
        "confirmacion_racha_lying_estabilizado_frames": None,
    }
    fila_confirmacion = None
    criterio = None
    primera_pos_primaria = next(
        (f.get("frame_position") for f in frames if f.get("fall_primario_evento")),
        None,
    )
    if primera_pos_primaria is not None:
        candidatas = [
            t for t in tracks
            if t.get("frame_position") == primera_pos_primaria
            and (_estado(t.get("fall_status")) == "CONFIRMED" or t.get("fall_event_ns") is not None)
        ]
        if candidatas:
            fila_confirmacion = sorted(
                candidatas, key=lambda t: (str(t.get("track_id")),)
            )[0]
            criterio = "primario"
    if fila_confirmacion is None:
        confirmadas = [
            t for t in tracks
            if _estado(t.get("fall_status")) == "CONFIRMED" or t.get("fall_event_ns") is not None
        ]
        if confirmadas:
            fila_confirmacion = min(
                confirmadas,
                key=lambda t: (t.get("frame_position", 0), t.get("timestamp_ns", 0)),
            )
            criterio = "any_track"
    if fila_confirmacion is not None:
        tid = fila_confirmacion.get("track_id")
        filas_track = por_track.get(tid, [])
        pos_confirmacion = fila_confirmacion.get("frame_position")
        primera_pos_candidato_track = min(
            (t.get("frame_position") for t in filas_track
             if (_estado(t.get("fall_status")) == "CANDIDATE"
                 or t.get("glue_candidate_transition_inferred") == "candidate_entered_inferred")
             and t.get("frame_position") is not None),
            default=None,
        )
        limite_previo = primera_pos_candidato_track
        if limite_previo is None:
            limite_previo = pos_confirmacion
        previo_erecto = any(
            _estado(t.get("stabilized_posture")) in ("STANDING", "SITTING")
            and (t.get("frame_position") or 0) < (limite_previo or 0)
            for t in filas_track
        )
        filas_lying_previas = [
            t for t in filas_track
            if _es_lying(t.get("stabilized_posture"))
            and (t.get("timestamp_ns") or 0) <= (fila_confirmacion.get("timestamp_ns") or 0)
        ]
        duracion_previa_ns = None
        frames_previos = None
        if filas_lying_previas:
            primera = min(
                filas_lying_previas,
                key=lambda t: (t.get("timestamp_ns", 0), t.get("frame_position", 0)),
            )
            duracion_previa_ns = int(fila_confirmacion["timestamp_ns"]) - int(primera["timestamp_ns"])
            frames_previos = int(pos_confirmacion) - int(primera["frame_position"])
        racha = 0
        esperada = pos_confirmacion
        por_posicion = {t.get("frame_position"): t for t in filas_track}
        while esperada in por_posicion and _es_lying(por_posicion[esperada].get("stabilized_posture")):
            racha += 1
            esperada -= 1
        confirmacion = {
            "confirmacion_track_id": tid,
            "confirmacion_criterio": criterio,
            "confirmacion_posicion": pos_confirmacion,
            "confirmacion_timestamp_ns": fila_confirmacion.get("timestamp_ns"),
            "confirmacion_hits": fila_confirmacion.get("hits"),
            "confirmacion_edad_track_ns": fila_confirmacion.get("glue_track_age_ns"),
            "confirmacion_previo_erecto_estabilizado": previo_erecto,
            "confirmacion_duracion_lying_estabilizado_previa_ns": duracion_previa_ns,
            "confirmacion_frames_lying_estabilizado_previos": frames_previos,
            "confirmacion_racha_lying_estabilizado_frames": racha,
        }

    # Descent proxy (derived; formula in the docstring).
    mejor_rango = None
    mejor_firmado = None
    for filas in por_track.values():
        puntos = [
            (_hip_y_mid(t), t)
            for t in filas
            if _hip_y_mid(t) is not None
        ]
        if len(puntos) < 2:
            continue
        alturas = []
        for _y, fila in puntos:
            bbox = fila.get("bbox") or []
            if len(bbox) == 4:
                alturas.append(abs(float(bbox[3]) - float(bbox[1])))
            elif (fila.get("geometry") or {}).get("bbox_height_px") is not None:
                alturas.append(abs(float(fila["geometry"]["bbox_height_px"])))
        altura_max = max(alturas, default=0)
        if altura_max <= 0:
            continue
        ys = [p[0] for p in puntos]
        rango = (max(ys) - min(ys)) / altura_max
        if mejor_rango is None or rango > mejor_rango:
            mejor_rango = rango
            mejor_firmado = (ys[-1] - ys[0]) / altura_max

    intervalos_ns = []
    for anterior_f, frame in zip(frames, frames[1:]):
        if frame.get("timestamp_ns") is not None and anterior_f.get("timestamp_ns") is not None:
            intervalos_ns.append(int(frame["timestamp_ns"]) - int(anterior_f["timestamp_ns"]))

    transiciones_primario = {"entradas": 0, "salidas": 0}
    est_previo = None
    for frame in frames:
        status = _estado(frame.get("fall_primario_status"))
        if status == "CANDIDATE" and est_previo != "CANDIDATE":
            transiciones_primario["entradas"] += 1
        if status != "CANDIDATE" and est_previo == "CANDIDATE":
            transiciones_primario["salidas"] += 1
        est_previo = status

    duracion_ns = (
        int(ultimo_ts) - int(primer_ts)
        if ultimo_ts is not None and primer_ts is not None
        else None
    )
    kp_total = _kp_stats(tracks)
    return {
        "event_id": identidad.get("event_id"),
        "dataset": identidad.get("dataset"),
        "label": identidad.get("label"),
        "n_frames": len(frames),
        "n_filas_track": len(tracks),
        "n_tracks_distintos": len(por_track),
        "n_detecciones_raw_total": sum(int(f.get("n_detections_raw") or 0) for f in frames),
        "n_frames_sin_tracks": sum(1 for f in frames if not f.get("n_tracks_present")),
        "primer_timestamp_ns": primer_ts,
        "ultimo_timestamp_ns": ultimo_ts,
        "ultima_posicion_frame": ultima_posicion,
        "duracion_ns": duracion_ns,
        "duracion_s": (duracion_ns / 1e9) if duracion_ns is not None else None,
        "predicho_primario": predicho_primario,
        "predicho_any_track": predicho_any,
        "candidato_primario_observado": candidato_primario,
        "candidato_any_observado": candidato_any,
        "candidato_activo_al_final": candidato_activo_al_final,
        "estabilizado_lying_activo_al_final": estabilizado_lying_activo_al_final,
        "candidato_salio_a_normal_antes_del_final": candidato_salio,
        "track_candidato_desaparecido_antes_del_final": track_desaparecido_candidato,
        "ultimo_status_primario": ultimo_status_primario,
        "transiciones_candidato_primario_derivadas": transiciones_primario,
        "transiciones_candidato_any_inferidas": {
            "entradas": sum(
                1 for t in tracks
                if t.get("glue_candidate_transition_inferred") == "candidate_entered_inferred"
            ),
            "salidas": len(salidas_any),
        },
        "algun_raw_lying": runs_raw["total_frames"] > 0,
        "raw_lying_total_frames": runs_raw["total_frames"],
        "raw_lying_n_runs": runs_raw["n_runs"],
        "raw_lying_longest_frames": runs_raw["longest_frames"],
        "raw_lying_longest_ns": runs_raw["longest_ns"],
        "raw_lying_total_span_ns": runs_raw["total_span_ns"],
        "raw_lying_runs_frames": runs_raw["runs_frames"],
        "algun_estabilizado_lying": runs_estab["total_frames"] > 0,
        "estabilizado_lying_total_frames": runs_estab["total_frames"],
        "estabilizado_lying_n_runs": runs_estab["n_runs"],
        "estabilizado_lying_longest_frames": runs_estab["longest_frames"],
        "estabilizado_lying_longest_ns": runs_estab["longest_ns"],
        "estabilizado_lying_total_span_ns": runs_estab["total_span_ns"],
        "estabilizado_lying_runs_frames": runs_estab["runs_frames"],
        "estabilizado_lying_runs_ns": runs_estab["runs_ns"],
        "primer_estabilizado_lying_posicion": (
            primer_estab.get("frame_position") if primer_estab else None
        ),
        "primer_estabilizado_lying_timestamp_ns": (
            primer_estab.get("timestamp_ns") if primer_estab else None
        ),
        "ultimo_estabilizado_lying_posicion": (
            ultimo_estab.get("frame_position") if ultimo_estab else None
        ),
        "ultimo_estabilizado_lying_timestamp_ns": (
            ultimo_estab.get("timestamp_ns") if ultimo_estab else None
        ),
        "frames_desde_ultimo_estabilizado_lying": (
            int(ultima_posicion) - int(ultimo_estab["frame_position"])
            if ultimo_estab and ultima_posicion is not None
            else None
        ),
        "ns_desde_ultimo_estabilizado_lying": (
            int(ultimo_ts) - int(ultimo_estab["timestamp_ns"])
            if ultimo_estab and ultimo_ts is not None
            else None
        ),
        "primer_candidato_posicion": primer_candidato_pos,
        "fragmentacion_probable": fragmentacion_probable,
        "fragmentacion_derivada": {
            "n_reapariciones_mismo_id_tras_750ms": n_reaparicion_mismo_id,
            "n_huecos_sin_tracks_mayores_750ms": n_huecos_sin_tracks,
            "max_glue_frames_since_track_seen": max_frames_desde_visto,
            "salida_candidato_coincide_con_hueco": salida_coincide_hueco,
            "nota": "Heurística derivada de las trazas; coincidencia temporal, no causalidad demostrada.",
        },
        "kp_confianza_media_total_track_rows": kp_total["media"],
        "kp_frac_menor_0_5_total_track_rows": kp_total["frac_menor_0_5"],
        "kp_alrededor_primer_estabilizado_lying": _alrededor(
            primer_estab.get("frame_position") if primer_estab else None
        ),
        "kp_alrededor_primer_candidato": _alrededor(primer_candidato_pos),
        "descenso_proxy_derivado_rango_normalizado": mejor_rango,
        "descenso_proxy_derivado_firmado_track_mayor_rango": mejor_firmado,
        "descenso_proxy_formula": (
            "(max_y_mitad_cadera - min_y_mitad_cadera) / altura_bbox_max_del_track; "
            "firmado = (y_ultima - y_primera) / altura_bbox_max_del_track"
        ),
        "n_intervalos_frame": len(intervalos_ns),
        "n_intervalos_dt_menor_62_5ms": sum(1 for dt in intervalos_ns if dt < UMBRAL_CONFIRMACION_NS),
        "mediana_dt_ns": statistics.median(intervalos_ns) if intervalos_ns else None,
        **confirmacion,
    }


# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------

_CAMPOS_FN_REQUERIDOS = (
    "algun_raw_lying",
    "algun_estabilizado_lying",
    "candidato_primario_observado",
    "candidato_any_observado",
    "candidato_activo_al_final",
    "estabilizado_lying_activo_al_final",
    "candidato_salio_a_normal_antes_del_final",
    "track_candidato_desaparecido_antes_del_final",
    "fragmentacion_probable",
)


def classify_fn(resumen: Mapping[str, Any]) -> dict[str, Any]:
    """Primary FN cause (+ secondary flags) from a per-event summary.

    Precedence: NO_VERIFICABLE (missing fields / no frames) > A > B > C >
    D/E by end state. F is only ever a secondary flag.
    """
    faltantes = [
        campo for campo in _CAMPOS_FN_REQUERIDOS
        if campo not in resumen or resumen.get(campo) is None
    ]
    if faltantes or resumen.get("n_frames") == 0:
        ambiguedades = [f"faltan_campos_verificables:{','.join(faltantes)}"]
        if resumen.get("n_frames") == 0:
            ambiguedades.append("sin_frames_en_traza")
        return {
            "causa_primaria": "NO_VERIFICABLE",
            "causas_secundarias": [],
            "ambiguedades": ambiguedades,
        }

    secundarias: list[str] = []
    ambiguedades: list[str] = []
    if resumen["fragmentacion_probable"]:
        secundarias.append("F_fragmentacion_probable")
    candidato_observado = bool(
        resumen["candidato_primario_observado"] or resumen["candidato_any_observado"]
    )

    if not resumen["algun_raw_lying"]:
        primaria = "A_nunca_lying_raw"
        if candidato_observado:
            ambiguedades.append("candidato_observado_sin_lying_raw")
    elif not resumen["algun_estabilizado_lying"]:
        primaria = "B_lying_raw_sin_estabilizar"
        if candidato_observado:
            ambiguedades.append("candidato_observado_sin_lying_estabilizado")
    elif not candidato_observado:
        primaria = "C_estabilizado_sin_candidato"
    else:
        activo = bool(resumen["candidato_activo_al_final"])
        salio = bool(resumen["candidato_salio_a_normal_antes_del_final"])
        if activo and salio:
            primaria = "D_candidato_no_confirmado_al_final"
            secundarias.append("E_candidato_caducado_o_limpiado")
            ambiguedades.append(
                "multiples_episodios_candidato_salio_y_sigue_activo_al_final"
            )
        elif activo:
            primaria = "D_candidato_no_confirmado_al_final"
        elif salio:
            primaria = "E_candidato_caducado_o_limpiado"
        elif (
            resumen["track_candidato_desaparecido_antes_del_final"]
            or resumen["estabilizado_lying_activo_al_final"]
        ):
            primaria = "D_candidato_no_confirmado_al_final"
            ambiguedades.append(
                "sin_salida_observada_track_candidato_desaparecido_o_lying_activo_al_final"
            )
        else:
            primaria = "NO_VERIFICABLE"
            ambiguedades.append("candidato_observado_sin_estado_final_determinable")

    return {
        "causa_primaria": primaria,
        "causas_secundarias": secundarias,
        "ambiguedades": ambiguedades,
        "candidato_observado_primario_o_any": candidato_observado,
    }


def classify_fp(
    resumen: Mapping[str, Any], escenario: str | None = None
) -> dict[str, Any]:
    """Descriptive FP activation context from the confirming track's traces.

    Categories are descriptive only: the intentional-lying labels come
    from the calibration report's `escenario` field and no intent is
    claimed beyond them.
    """
    escenario_original = escenario or resumen.get("escenario") or "sin_etiqueta"
    if escenario_original == "sin_caida_intencional_cama":
        intencion = "sin_caida_intencional_cama"
    elif escenario_original == "sin_caida_intencional_silla":
        intencion = "sin_caida_intencional_silla"
    else:
        intencion = "sin_etiqueta"

    categorias: list[str] = []
    if resumen.get("confirmacion_track_id") is None:
        categorias.append("NO_VERIFICABLE_sin_track_confirmante_en_trazas")
    else:
        if resumen.get("confirmacion_previo_erecto_estabilizado") is False:
            categorias.append("recumbente_inferido_sin_erecto_previo_estabilizado")
        hits = resumen.get("confirmacion_hits")
        if isinstance(hits, (int, float)) and hits <= 3:
            categorias.append("confirmacion_en_track_breve_hits_menor_o_igual_3")
        racha = resumen.get("confirmacion_racha_lying_estabilizado_frames")
        if isinstance(racha, (int, float)) and racha <= 1:
            categorias.append("lying_estabilizado_de_1_solo_frame_en_confirmacion")

    return {
        "categorias": categorias,
        "escenario_intencion": intencion,
        "escenario_original": escenario_original,
        "track_confirmante": {
            "track_id": resumen.get("confirmacion_track_id"),
            "criterio": resumen.get("confirmacion_criterio"),
            "posicion": resumen.get("confirmacion_posicion"),
            "timestamp_ns": resumen.get("confirmacion_timestamp_ns"),
            "hits_en_confirmacion": resumen.get("confirmacion_hits"),
            "edad_track_ns_en_confirmacion": resumen.get("confirmacion_edad_track_ns"),
            "previo_erecto_estabilizado": resumen.get(
                "confirmacion_previo_erecto_estabilizado"
            ),
            "duracion_lying_estabilizado_previa_ns": resumen.get(
                "confirmacion_duracion_lying_estabilizado_previa_ns"
            ),
            "frames_lying_estabilizado_previos": resumen.get(
                "confirmacion_frames_lying_estabilizado_previos"
            ),
            "racha_lying_estabilizado_frames_en_confirmacion": resumen.get(
                "confirmacion_racha_lying_estabilizado_frames"
            ),
        },
    }


# --------------------------------------------------------------------------
# Aggregates / confirmation-threshold analysis
# --------------------------------------------------------------------------

def banda_span(duracion_s: float | None) -> str:
    if duracion_s is None:
        return "sin_dato"
    if duracion_s < 5:
        return "menor_5s"
    if duracion_s < 30:
        return "5_a_menos_30s"
    return "mayor_o_igual_30s"


def _mediana(valores: Iterable[Any]) -> float | None:
    limpios = [float(v) for v in valores if isinstance(v, (int, float))]
    return statistics.median(limpios) if limpios else None


def _percentil_ordenado(valores: Sequence[float], porcentaje: float) -> float | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1, max(0, math.ceil(porcentaje * len(ordenados)) - 1))
    return ordenados[indice]


def _conteos_anidados(items: Sequence[Mapping[str, Any]], valor_fn) -> dict[str, Any]:
    anidados: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        for valor in valor_fn(item):
            anidados[str(item.get("_grupo"))][str(valor)] += 1
    return {
        grupo: dict(sorted(contadores.items()))
        for grupo, contadores in sorted(anidados.items())
    }


def _resumen_grupo(resumenes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(resumenes),
        "mediana_longest_estabilizado_frames": _mediana(
            r.get("estabilizado_lying_longest_frames") for r in resumenes
        ),
        "mediana_longest_estabilizado_ns": _mediana(
            r.get("estabilizado_lying_longest_ns") for r in resumenes
        ),
        "mediana_longest_raw_frames": _mediana(
            r.get("raw_lying_longest_frames") for r in resumenes
        ),
        "tasa_candidato_observado": (
            sum(
                1 for r in resumenes
                if r.get("candidato_primario_observado") or r.get("candidato_any_observado")
            )
            / len(resumenes)
            if resumenes else None
        ),
        "tasa_algun_estabilizado_lying": (
            sum(1 for r in resumenes if r.get("algun_estabilizado_lying")) / len(resumenes)
            if resumenes else None
        ),
        "mediana_kp_confianza_media": _mediana(
            r.get("kp_confianza_media_total_track_rows") for r in resumenes
        ),
        "mediana_duracion_s": _mediana(r.get("duracion_s") for r in resumenes),
        "mediana_confirmacion_hits": _mediana(
            r.get("confirmacion_hits") for r in resumenes
        ),
        "mediana_confirmacion_edad_track_ns": _mediana(
            r.get("confirmacion_edad_track_ns") for r in resumenes
        ),
        "mediana_confirmacion_racha_lying_frames": _mediana(
            r.get("confirmacion_racha_lying_estabilizado_frames") for r in resumenes
        ),
        "tasa_recumbente_inferido_sin_erecto_previo": (
            sum(
                1 for r in resumenes
                if r.get("confirmacion_previo_erecto_estabilizado") is False
            )
            / sum(
                1 for r in resumenes
                if r.get("confirmacion_previo_erecto_estabilizado") is not None
            )
            if any(r.get("confirmacion_previo_erecto_estabilizado") is not None for r in resumenes)
            else None
        ),
    }


def analizar_confirmacion_baja(tp_resumenes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    runs_frames = [
        int(n) for r in tp_resumenes for n in r.get("estabilizado_lying_runs_frames") or []
    ]
    runs_ns = [
        int(n) for r in tp_resumenes for n in r.get("estabilizado_lying_runs_ns") or []
    ]
    histograma = Counter(runs_frames)
    n_intervalos = sum(int(r.get("n_intervalos_frame") or 0) for r in tp_resumenes)
    n_cortos = sum(int(r.get("n_intervalos_dt_menor_62_5ms") or 0) for r in tp_resumenes)
    frac_cortos = (n_cortos / n_intervalos) if n_intervalos else None
    conclusion = (
        "A 8 FPS la rejilla de muestreo es de 125 ms entre observaciones: un umbral de confirmación "
        "de LYING de 62,5 ms ya queda por debajo de un único intervalo muestreado, así que bajarlo "
        "por debajo de 62,5 ms no puede crear observaciones nuevas ni adelantar la confirmación más "
        "allá del siguiente frame muestreado donde el intervalo real entre frames consecutivos sea "
        ">= 62,5 ms; el momento más temprano de confirmación lo fija la rejilla de 125 ms, no el "
        "umbral. Solo podría cambiar el resultado en intervalos reales < 62,5 ms (secuencias de "
        "timestamps irregulares o de mayor cadencia que la muestreada), y no puede rescatar causas "
        "sin raw LYING, sin LYING estabilizado o sin candidato (A/B/C). "
        f"En los controles TP: {n_cortos}/{n_intervalos} intervalos entre frames fueron <62,5 ms "
        f"(fracción {frac_cortos}); la mediana de dt por evento fue "
        f"{_mediana(r.get('mediana_dt_ns') for r in tp_resumenes)} ns. "
        "Esto es el análisis analítico pedido para O2; el barrido (<62,5 ms incluido) es O4."
    )
    return {
        "distribucion_runs_estabilizado_lying_tp_control": {
            "n_runs": len(runs_frames),
            "n_eventos_tp_control": len(tp_resumenes),
            "frames_minimo": min(runs_frames) if runs_frames else None,
            "frames_p10": _percentil_ordenado(runs_frames, 0.10),
            "frames_mediana": _mediana(runs_frames),
            "frames_p90": _percentil_ordenado(runs_frames, 0.90),
            "frames_maximo": max(runs_frames) if runs_frames else None,
            "ns_mediana": _mediana(runs_ns),
            "histograma_frames": {
                str(k): histograma[k] for k in sorted(histograma)
            },
            "longest_por_evento_mediana_frames": _mediana(
                r.get("estabilizado_lying_longest_frames") for r in tp_resumenes
            ),
        },
        "intervalos_entre_frames_tp_control": {
            "n_intervalos": n_intervalos,
            "n_menores_62_5ms": n_cortos,
            "fraccion_menores_62_5ms": frac_cortos,
            "mediana_dt_ns_por_evento": _mediana(
                r.get("mediana_dt_ns") for r in tp_resumenes
            ),
            "umbral_actual_ns": UMBRAL_CONFIRMACION_NS,
            "rejilla_8fps_ns": 125_000_000,
        },
        "conclusion_analitica": conclusion,
    }


# --------------------------------------------------------------------------
# Cache replay
# --------------------------------------------------------------------------

def cargar_eventos_calibracion(ruta: Path) -> list[dict[str, Any]]:
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    return list(datos["eventos_por_variante"][VARIANTE_CALIBRACION])


def indice_cache(cache_root: Path, cache_id: str) -> dict[str, Path]:
    directorio = cache_root / cache_id / "train"
    return {path.stem: path for path in sorted(directorio.rglob("*.jsonl"))}


def resumen_desde_cache(ruta: Path, cache_id: str) -> dict[str, Any]:
    header, frames = _read_event_cache(ruta, cache_id=cache_id, split="train")
    return resumen_evento(trazar_evento(header, frames, crear_motor_prueba))


def _extracto_comparacion(resumen: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "predicho_primario": resumen.get("predicho_primario"),
        "predicho_any_track": resumen.get("predicho_any_track"),
        "raw_lying_longest_frames": resumen.get("raw_lying_longest_frames"),
        "raw_lying_longest_ns": resumen.get("raw_lying_longest_ns"),
        "raw_lying_total_frames": resumen.get("raw_lying_total_frames"),
        "estabilizado_lying_longest_frames": resumen.get(
            "estabilizado_lying_longest_frames"
        ),
        "estabilizado_lying_longest_ns": resumen.get("estabilizado_lying_longest_ns"),
        "estabilizado_lying_total_frames": resumen.get(
            "estabilizado_lying_total_frames"
        ),
        "algun_raw_lying": resumen.get("algun_raw_lying"),
        "algun_estabilizado_lying": resumen.get("algun_estabilizado_lying"),
        "candidato_any_observado": resumen.get("candidato_any_observado"),
        "candidato_primario_observado": resumen.get("candidato_primario_observado"),
        "candidato_activo_al_final": resumen.get("candidato_activo_al_final"),
        "candidato_salio_a_normal_antes_del_final": resumen.get(
            "candidato_salio_a_normal_antes_del_final"
        ),
        "transiciones_candidato_any_inferidas": resumen.get(
            "transiciones_candidato_any_inferidas"
        ),
        "descenso_proxy_derivado_rango_normalizado": resumen.get(
            "descenso_proxy_derivado_rango_normalizado"
        ),
        "descenso_proxy_derivado_firmado_track_mayor_rango": resumen.get(
            "descenso_proxy_derivado_firmado_track_mayor_rango"
        ),
        "kp_confianza_media_total_track_rows": resumen.get(
            "kp_confianza_media_total_track_rows"
        ),
        "n_frames": resumen.get("n_frames"),
        "n_tracks_distintos": resumen.get("n_tracks_distintos"),
    }


def main() -> int:
    raiz_cache = ROOT / "artifacts" / "prediction_cache"
    ruta_def = ROOT / "experiments" / "permanencia" / "salidas" / "calibracion_definitiva_s24.json"
    ruta_prov = (
        ROOT / "experiments" / "permanencia" / "salidas" / "calibracion_train.json"
    )
    eventos_def = cargar_eventos_calibracion(ruta_def)
    eventos_prov = cargar_eventos_calibracion(ruta_prov)
    seleccion, transiciones = construir_seleccion(
        eventos_def, eventos_prov, objetivo_controles=40
    )

    indice_def = indice_cache(raiz_cache, CACHE_DEFINITIVA_ID)
    indice_prov = indice_cache(raiz_cache, CACHE_PROVISIONAL_ID)

    resumenes_def: dict[str, dict[str, Any]] = {}
    eventos_salida: list[dict[str, Any]] = []
    discrepancias_replay: list[str] = []
    for evento in seleccion:
        event_id = str(evento["event_id"])
        resumen = resumen_desde_cache(indice_def[event_id], CACHE_DEFINITIVA_ID)
        resumenes_def[event_id] = resumen
        if bool(resumen.get("predicho_primario")) != bool(evento["predicho_sombra"]):
            discrepancias_replay.append(event_id)
        entrada: dict[str, Any] = {
            "event_id": event_id,
            "dataset": evento.get("dataset"),
            "escenario": evento.get("escenario"),
            "label": evento.get("label"),
            "clase_o2": evento["clase_o2"],
            "muestreo": evento.get("muestreo"),
            "predicho_sombra_definitivo_calibracion": bool(evento["predicho_sombra"]),
            "predicho_prov_sombra": evento.get("predicho_prov_sombra"),
            "transicion_prov_def": evento.get("transicion_prov_def"),
            "es_recuperado_fn_a_tp": evento.get("es_recuperado_fn_a_tp"),
            "es_empeorado_tp_a_fn": evento.get("es_empeorado_tp_a_fn"),
            "banda_span": banda_span(resumen.get("duracion_s")),
            "resumen": resumen,
            "clasificacion_fn": None,
            "clasificacion_fp": None,
        }
        if evento["clase_o2"] == "FN":
            entrada["clasificacion_fn"] = classify_fn(resumen)
        elif evento["clase_o2"] == "FP":
            entrada["clasificacion_fp"] = classify_fp(
                resumen, escenario=evento.get("escenario")
            )
        eventos_salida.append(entrada)

    # The 15 transition events: same glue over the provisional cache.
    eventos15 = [
        *transiciones["empeorados_tp_a_fn"],
        *transiciones["recuperados_fn_a_tp"],
    ]
    comparacion15: list[dict[str, Any]] = []
    for event_id in eventos15:
        if event_id not in resumenes_def:
            resumenes_def[event_id] = resumen_desde_cache(
                indice_def[event_id], CACHE_DEFINITIVA_ID
            )
        resumen_prov = resumen_desde_cache(
            indice_prov[event_id], CACHE_PROVISIONAL_ID
        )
        comparacion15.append(
            {
                "event_id": event_id,
                "transicion": (
                    "empeorado_tp_prov_a_fn_def"
                    if event_id in transiciones["empeorados_tp_a_fn"]
                    else "recuperado_fn_prov_a_tp_def"
                ),
                "definitivo": _extracto_comparacion(resumenes_def[event_id]),
                "provisional": _extracto_comparacion(resumen_prov),
            }
        )

    filas_fn = [e for e in eventos_salida if e["clase_o2"] == "FN"]
    filas_fp = [e for e in eventos_salida if e["clase_o2"] == "FP"]
    resumenes_por_clase = {
        clase: [e["resumen"] for e in eventos_salida if e["clase_o2"] == clase]
        for clase in ("FN", "FP", "TP_control", "TN_control")
    }

    def _con_grupo(filas, campo):
        return [{**f, "_grupo": f.get(campo)} for f in filas]

    agregados = {
        "fn_por_causa": dict(sorted(Counter(
            e["clasificacion_fn"]["causa_primaria"] for e in filas_fn
        ).items())),
        "fn_por_causa_por_dataset": _conteos_anidados(
            _con_grupo(filas_fn, "dataset"),
            lambda e: [e["clasificacion_fn"]["causa_primaria"]],
        ),
        "fn_por_causa_por_escenario": _conteos_anidados(
            _con_grupo(filas_fn, "escenario"),
            lambda e: [e["clasificacion_fn"]["causa_primaria"]],
        ),
        "fn_por_causa_por_banda_span": _conteos_anidados(
            _con_grupo(filas_fn, "banda_span"),
            lambda e: [e["clasificacion_fn"]["causa_primaria"]],
        ),
        "fn_flags_secundarios": dict(sorted(Counter(
            flag for e in filas_fn for flag in e["clasificacion_fn"]["causas_secundarias"]
        ).items())),
        "fp_por_categoria": dict(sorted(Counter(
            cat for e in filas_fp for cat in e["clasificacion_fp"]["categorias"]
        ).items())),
        "fp_por_categoria_por_dataset": _conteos_anidados(
            _con_grupo(filas_fp, "dataset"),
            lambda e: e["clasificacion_fp"]["categorias"],
        ),
        "fp_por_categoria_por_escenario": _conteos_anidados(
            _con_grupo(filas_fp, "escenario"),
            lambda e: e["clasificacion_fp"]["categorias"],
        ),
        "fp_por_categoria_por_banda_span": _conteos_anidados(
            _con_grupo(filas_fp, "banda_span"),
            lambda e: e["clasificacion_fp"]["categorias"],
        ),
        "fp_por_escenario_intencion": dict(sorted(Counter(
            e["clasificacion_fp"]["escenario_intencion"] for e in filas_fp
        ).items())),
        "medianas_por_clase": {
            clase: _resumen_grupo(resumenes)
            for clase, resumenes in resumenes_por_clase.items()
        },
    }

    ambiguos = [
        {
            "event_id": e["event_id"],
            "clase_o2": e["clase_o2"],
            "dataset": e["dataset"],
            "escenario": e["escenario"],
            "causa_primaria_fn": (
                e["clasificacion_fn"]["causa_primaria"] if e["clasificacion_fn"] else None
            ),
            "ambiguedades": e["clasificacion_fn"]["ambiguedades"],
            "causas_secundarias": e["clasificacion_fn"]["causas_secundarias"],
        }
        for e in filas_fn
        if e["clasificacion_fn"]["ambiguedades"]
        or e["clasificacion_fn"]["causas_secundarias"]
        or e["clasificacion_fn"]["causa_primaria"] == "NO_VERIFICABLE"
    ]

    salida = {
        "schema_version": 1,
        "tarea": "S25/T39 O2 diagnostico causal del modelo definitivo (52 FN + 58 FP + controles)",
        "cache_definitiva_id": CACHE_DEFINITIVA_ID,
        "cache_provisional_id": CACHE_PROVISIONAL_ID,
        "split": "train",
        "fabrica_motor": "crear_motor_prueba (visor, multi-track) via trazar_evento O1",
        "seleccion": {
            "regla": (
                "Todos los FN (fall, predicho_sombra=false) y FP (not_fallen, "
                "predicho=true) de calibracion_definitiva_s24.json; controles TP/TN "
                "muestra estratificada por dataset (cuota proporcional por tamaño del "
                "dataset, resto mayor; stride fijo floor(i*n_dataset/cuota) sobre "
                "event_ids ordenados; objetivo 40 por clase). Recuperados FN->TP "
                "forzados en controles TP si el stride no los captura. Mixed excluidos."
            ),
            "conteos": dict(sorted(Counter(
                e["clase_o2"] for e in eventos_salida
            ).items())),
            "transiciones_prov_def": transiciones,
        },
        "taxonomia_fn": TAXONOMIA_FN,
        "precedencia_fn": [
            "NO_VERIFICABLE si faltan campos o no hay frames",
            "A antes que B antes que C",
            "D/E por estado al final (activo al final -> D; salida a NORMAL -> E; ambos -> D con ambigüedad)",
            "F solo como flag secundario",
        ],
        "definiciones_caracteristicas": {
            "predicho_primario": "Algún frame con fall_primario_evento=true (criterio del calibrador).",
            "predicho_any_track": "Algún track CONFIRMED / fall_event_ns no nulo.",
            "runs_lying": "Runs por track de filas presentes contiguas (posiciones consecutivas) con la postura indicada; duración ns = último ts - primer ts del run.",
            "fragmentacion_probable_derivada": "Candidato observado y (track candidato desaparece antes del final, o una salida de candidato coincide a ±1/+2 frames con una reaparición tras hueco >750 ms).",
            "kp_stats": "Sobre filas track (detecciones que llegaron a track); media y fracción <0,5 de las 17 confianzas; ventana ±2 frames alrededor del ancla.",
            "descenso_proxy_derivado": "(max_y_mitad_cadera - min_y_mitad_cadera) / altura_bbox_max_del_track, máximo sobre tracks; firmado = (y_última - y_primera)/altura_max en ese track.",
            "recumbente_inferido_fp": "El track confirmante entra en candidato/confirma sin ningún STANDING/SITTING estabilizado previo en ese track.",
            "banda_span": "Por duración del evento en las trazas: <5s, 5 a <30s, >=30s.",
        },
        "verificacion_replay": {
            "n_eventos_seleccionados": len(eventos_salida),
            "n_predicho_primario_coincide_calibracion": (
                len(eventos_salida) - len(discrepancias_replay)
            ),
            "discrepancias_event_ids": discrepancias_replay,
        },
        "eventos": eventos_salida,
        "agregados": agregados,
        "comparacion_prov_def_15": comparacion15,
        "confirmacion_menor_62_5ms": analizar_confirmacion_baja(
            resumenes_por_clase["TP_control"]
        ),
        "eventos_ambiguos_revision_visual": ambiguos,
        "limitaciones": [
            "Las transiciones de candidato son inferidas por el glue desde fall_status, nunca estado privado del motor.",
            "Fragmentación y descenso son heurísticas derivadas etiquetadas; la coincidencia temporal no demuestra causalidad.",
            "Las estadísticas de keypoints cubren solo filas track; detecciones sin track no están en las trazas O1.",
            "La intención en FP es solo la etiqueta `escenario` del informe de calibración; no se afirma intención más allá de ella.",
            "Controles TP/TN son una muestra (~40/clase), no el censo; FN y FP sí son censo (52/58).",
            "El análisis <62,5 ms es analítico desde las trazas y la rejilla de 8 FPS; el barrido de umbrales es O4.",
            "Sin revisión visual Playwright en este worker: los ambiguos quedan listados para el padre.",
        ],
    }

    ruta_salida = (
        ROOT / "experiments" / "s25_motor" / "salidas" / "o2_diagnostico_definitivo_s24.json"
    )
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    ruta_salida.write_text(
        json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    medianas = agregados["medianas_por_clase"]
    print(f"O2 eventos={len(eventos_salida)} (FN={len(filas_fn)} FP={len(filas_fp)} "
          f"TP_control={len(resumenes_por_clase['TP_control'])} "
          f"TN_control={len(resumenes_por_clase['TN_control'])})")
    print(f"FN por causa: {agregados['fn_por_causa']}")
    print(f"FN flags secundarios: {agregados['fn_flags_secundarios']}")
    print(f"FP por categoria: {agregados['fp_por_categoria']}")
    print(f"FP por escenario_intencion: {agregados['fp_por_escenario_intencion']}")
    for clase in ("TP_control", "TN_control", "FN", "FP"):
        m = medianas[clase]
        print(
            f"{clase}: mediana_longest_estab_frames={m['mediana_longest_estabilizado_frames']} "
            f"mediana_longest_estab_ns={m['mediana_longest_estabilizado_ns']} "
            f"tasa_candidato={m['tasa_candidato_observado']}"
        )
    print("Empeorados/recuperados (def vs prov, longest estabilizado frames):")
    for fila in comparacion15:
        print(
            f"  {fila['event_id']} [{fila['transicion']}] "
            f"def={fila['definitivo']['estabilizado_lying_longest_frames']}f/"
            f"{fila['definitivo']['estabilizado_lying_longest_ns']}ns "
            f"prov={fila['provisional']['estabilizado_lying_longest_frames']}f/"
            f"{fila['provisional']['estabilizado_lying_longest_ns']}ns"
        )
    print(f"Ambiguos para revision visual: {len(ambiguos)}")
    print(f"Verificacion replay primario: "
          f"{salida['verificacion_replay']['n_predicho_primario_coincide_calibracion']}/"
          f"{len(eventos_salida)} coinciden")
    print(f"Salida: {ruta_salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
