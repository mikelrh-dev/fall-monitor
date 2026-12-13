"""S26/T50 Wave 5: repeat the O2 causal diagnosis under C2 with traces.

Replays the C2 errors (41 FN + 47 FP, tabular census) plus stratified
TP/TN controls through ``trazar_evento`` with the DEFAULT visor factory
``crear_motor_prueba`` (C2 since Wave 4), reading the definitive cache
(train, read-only) in memory only. Per-event features come from trace
rows only: the O2 summary (``resumen_evento``, imported, not copied)
extended with ``CandidateTrace`` fields (activation, cues, thresholds,
outcomes, candidate->confirmation elapsed, late-candidate flag).

The recovered/worsened transition events (BASE->C2) are additionally
replayed with a BASE factory built from the Wave 0 snapshot
``configs/visor_base_definitivo.json`` (``ShadowRuleEngine`` directly)
for onset comparison. ``configs/visor_prueba.json`` is never read
directly: C2 comes only through ``crear_motor_prueba``.

``lying_confirmation_ns`` is NOT a ``CandidateTrace`` field. For the
D-by-elapsed branch it is taken from the replay engine settings
obtained via the factory (C2) / snapshot settings object (BASE) and
stored per-summary as ``lying_confirmation_ns`` with its source
documented in metadata; synthetic tests inject it the same way.

FN taxonomy v2 (pure ``clasificar_fn_c2``; see its docstring for the
exact precedence): A nunca_lying_raw, B raw_sin_estabilizar,
C estabilizado_sin_candidato, D candidato_tardio_sin_confirmar
(late-by-position outranks E; elapsed-only D ranks below E),
E candidato_caducado_o_rechazado, F fragmentacion_probable (secondary
flag only), NO_VERIFICABLE (missing fields or fits none).

Run (from the repo root, CPU, single thread):
    python -B experiments/s25_motor/diagnostico_c2_s26.py
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

from experiments.s25_motor.analizar_casos_o2 import (  # noqa: E402
    VARIANTE_CALIBRACION,
    banda_span,
    resumen_evento,
    seleccionar_controles,
)
from experiments.s25_motor.trazar_cache_tracks import trazar_evento  # noqa: E402

CACHE_DEFINITIVA_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"

RUTA_PREDICCIONES = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "predicciones_por_config_s24.json"
)
RUTA_CALIBRACION = (
    ROOT
    / "experiments"
    / "permanencia"
    / "salidas"
    / "calibracion_definitiva_s24.json"
)
SNAPSHOT_BASE_PATH = ROOT / "configs" / "visor_base_definitivo.json"
RUTA_SALIDA = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "diagnostico_c2_s26.json"
)

OVERLAY_C2: dict[str, Any] = {
    "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
    "fall": {"min_motion_window_ns": 100000000},
}
OVERLAY_BASE: dict[str, Any] = {}

# Discovered by overlay lookup below and asserted against these ids; the
# ids are never used as lookup keys.
CONFIG_ID_BASE_ESPERADO = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
CONFIG_ID_C2_ESPERADO = "57c82c1f9ebac49cea613efb5a28ee81805ec0060c8664705495de17d37ebe2d"
CONTEOS_ESPERADOS = {
    "BASE": {"tp": 341, "fp": 58, "fn": 52, "tn": 201},
    "C2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212},
}
ESCENARIOS_CAMA_SILLA = {"caida_desde_cama", "caida_desde_silla"}

TAXONOMIA_FN_C2 = {
    "A_nunca_lying_raw": "Ningún track llega nunca a postura raw LYING en el evento (resumen O2).",
    "B_raw_sin_estabilizar": "Existe raw LYING pero nunca LYING estabilizado (resumen O2).",
    "C_estabilizado_sin_candidato": "Existe LYING estabilizado pero ninguna traza de track registra activación (outcome activado, o fuente de activación inferida) en todo el evento.",
    "D_candidato_tardio_sin_confirmar": "Activación registrada, nunca confirmado, y (activación tardía por posición/presentación o elapsed candidato->fin del evento menor que lying_confirmation_ns).",
    "E_candidato_caducado_o_rechazado": "Activación registrada, nunca confirmado, y una traza candidato_caducado o recuperacion_observada ocurre en algún track.",
    "F_fragmentacion_probable": "Flag secundario O2 (fragmentacion_probable del resumen): coincidencia derivada con hueco/reaparición >750 ms. Nunca causa primaria.",
    "NO_VERIFICABLE": "Falta un campo necesario o el evento no encaja en A/B/C/D/E con las definiciones v2; se lista el motivo, no se inventa causa.",
}
PRECEDENCIA_FN_C2 = [
    "NO_VERIFICABLE si falta un campo requerido (ausente o None en los booleanos) o n_frames==0",
    "A antes que B antes que C",
    "D-tardio (fits_d_tardio) antes que E",
    "E antes que D-solo-por-elapsed (fits_d_elapsed sin tardanza)",
    "NO_VERIFICABLE si no encaja en ninguna (p. ej. activado sin confirmar, sin tardanza, sin caducidad/recuperación y con elapsed >= lying_confirmation)",
    "F solo como flag secundario; la causa perdedora D/E también va como secundaria cuando ambas encajan",
]

_CAMPOS_FN_REQUERIDOS = (
    "n_frames",
    "algun_raw_lying",
    "algun_estabilizado_lying",
    "fragmentacion_probable",
    "hay_activacion_trace",
    "hay_confirmado_trace",
    "hay_caducado_trace",
    "hay_recuperacion_trace",
    "candidato_tardio",
    "elapsed_candidato_al_final_ns",
    "lying_confirmation_ns",
)
_CAMPOS_FN_BOOLEANOS = (
    "algun_raw_lying",
    "algun_estabilizado_lying",
    "fragmentacion_probable",
    "hay_activacion_trace",
    "hay_confirmado_trace",
    "hay_caducado_trace",
    "hay_recuperacion_trace",
    "candidato_tardio",
)


# --------------------------------------------------------------------------
# Tabular selection (predictions file + definitive calibration labels)
# --------------------------------------------------------------------------

def identificar_config_por_overlay(
    fuente_por_config: Mapping[str, Any], overlay: Mapping[str, Any]
) -> str:
    """Unique config id whose recorded overlay equals ``overlay`` exactly."""
    coincidencias = [
        str(config_id)
        for config_id, fuente in fuente_por_config.items()
        if isinstance(fuente, Mapping) and fuente.get("overlay", {}) == dict(overlay)
    ]
    if len(coincidencias) != 1:
        raise ValueError(
            f"se esperaban exactamente 1 config con overlay {dict(overlay)} "
            f"y hay {len(coincidencias)}: {sorted(coincidencias)}"
        )
    return coincidencias[0]


def _conteos_desde_tabla(
    eventos: Sequence[Mapping[str, Any]], clave_pred: str
) -> dict[str, int]:
    conteos = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0}
    for evento in eventos:
        label = str(evento.get("label"))
        predicho = bool(evento[clave_pred])
        if label == "mixed":
            conteos["mixed"] += 1
        elif label == "fall":
            conteos["tp" if predicho else "fn"] += 1
        else:
            conteos["fp" if predicho else "tn"] += 1
    return conteos


def construir_seleccion_c2(
    eventos: Sequence[Mapping[str, Any]], objetivo_controles: int = 40
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """C2 FN/FP census + stratified TP/TN controls + BASE->C2 transitions.

    ``eventos`` are tabular rows with event_id/dataset/(escenario)/label
    and boolean ``pred_base``/``pred_c2`` (joined by the caller in a
    fixed order). Controls reuse the O2 deterministic selection
    (``seleccionar_controles``: proportional-by-dataset quota, fixed
    stride over sorted event_ids). Recovered events (BASE FN -> C2 TP)
    are force-added to TP controls when the stride missed them (O2
    approach; the target is approximate). Worsened events (BASE TP ->
    C2 FN) are already inside the FN census.
    """
    def _es_recuperado(evento: Mapping[str, Any]) -> bool:
        return (
            evento.get("label") == "fall"
            and not bool(evento["pred_base"])
            and bool(evento["pred_c2"])
        )

    def _es_empeorado(evento: Mapping[str, Any]) -> bool:
        return (
            evento.get("label") == "fall"
            and bool(evento["pred_base"])
            and not bool(evento["pred_c2"])
        )

    fn_c2 = [
        e for e in eventos
        if e.get("label") == "fall" and not bool(e["pred_c2"])
    ]
    fp_c2 = [
        e for e in eventos
        if e.get("label") == "not_fallen" and bool(e["pred_c2"])
    ]
    tp_c2 = [
        e for e in eventos
        if e.get("label") == "fall" and bool(e["pred_c2"])
    ]
    tn_c2 = [
        e for e in eventos
        if e.get("label") == "not_fallen" and not bool(e["pred_c2"])
    ]

    tp_control = seleccionar_controles(tp_c2, objetivo_controles)
    tn_control = seleccionar_controles(tn_c2, objetivo_controles)
    ids_tp_control = {str(e["event_id"]) for e in tp_control}
    recuperados = sorted(str(e["event_id"]) for e in eventos if _es_recuperado(e))
    tp_por_id = {str(e["event_id"]): e for e in tp_c2}
    forzados = [
        dict(tp_por_id[event_id])
        for event_id in recuperados
        if event_id not in ids_tp_control
    ]

    def _preparar(
        evento: Mapping[str, Any], clase: str, muestreo: str
    ) -> dict[str, Any]:
        pred_base = bool(evento["pred_base"])
        pred_c2 = bool(evento["pred_c2"])
        if _es_recuperado(evento):
            etiqueta = "recuperado_FNbase_TPc2"
        elif _es_empeorado(evento):
            etiqueta = "empeorado_TPbase_FNc2"
        else:
            etiqueta = f"{evento.get('label')}: base={pred_base}->c2={pred_c2}"
        return {
            "event_id": str(evento["event_id"]),
            "dataset": evento.get("dataset"),
            "escenario": evento.get("escenario"),
            "label": evento.get("label"),
            "pred_base_tabular": pred_base,
            "pred_c2_tabular": pred_c2,
            "clase_s26": clase,
            "muestreo": muestreo,
            "transicion_base_c2": etiqueta,
            "es_recuperado_fnbase_tpc2": _es_recuperado(evento),
            "es_empeorado_tpbase_fnc2": _es_empeorado(evento),
        }

    seleccionados = (
        [
            _preparar(e, "FN_C2", "todos")
            for e in sorted(fn_c2, key=lambda x: str(x["event_id"]))
        ]
        + [
            _preparar(e, "FP_C2", "todos")
            for e in sorted(fp_c2, key=lambda x: str(x["event_id"]))
        ]
        + [
            _preparar(e, "TP_control", "muestreo_estratificado_stride_o2")
            for e in tp_control
        ]
        + [
            _preparar(e, "TP_control", "recuperado_forzado_para_comparacion")
            for e in forzados
        ]
        + [
            _preparar(e, "TN_control", "muestreo_estratificado_stride_o2")
            for e in tn_control
        ]
    )
    info = {
        "conteos_tabulares": {
            "BASE": _conteos_desde_tabla(eventos, "pred_base"),
            "C2": _conteos_desde_tabla(eventos, "pred_c2"),
        },
        "conteos_por_clase": dict(
            sorted(Counter(e["clase_s26"] for e in seleccionados).items())
        ),
        "transiciones": {
            "recuperados_fnbase_tpc2": recuperados,
            "empeorados_tpbase_fnc2": sorted(
                str(e["event_id"]) for e in eventos if _es_empeorado(e)
            ),
            "objetivo_controles_por_clase": objetivo_controles,
            "n_tp_control_muestreados": len(tp_control),
            "n_tp_control_recuperados_forzados": len(forzados),
            "n_tn_control_muestreados": len(tn_control),
        },
        "n_eventos_tabla": len(eventos),
    }
    return seleccionados, info


def _exigir(condicion: bool, mensaje: str) -> None:
    if not condicion:
        raise AssertionError(mensaje)


def cargar_tabla_c2() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load predictions + labels, identify BASE/C2 by overlay, assert counts."""
    predicciones = json.loads(RUTA_PREDICCIONES.read_text(encoding="utf-8"))
    metadata = predicciones["metadata"]
    event_ids = [str(e) for e in metadata["event_ids"]]
    fuente = metadata["fuente_por_config"]
    vectores = predicciones["predicciones"]

    base_id = identificar_config_por_overlay(fuente, OVERLAY_BASE)
    c2_id = identificar_config_por_overlay(fuente, OVERLAY_C2)
    _exigir(base_id == CONFIG_ID_BASE_ESPERADO,
            f"BASE id por overlay != esperado: {base_id}")
    _exigir(c2_id == CONFIG_ID_C2_ESPERADO,
            f"C2 id por overlay != esperado: {c2_id}")
    _exigir(fuente[base_id].get("overlay", {}) == OVERLAY_BASE,
            "overlay BASE no coincide al re-verificar")
    _exigir(fuente[c2_id].get("overlay", {}) == OVERLAY_C2,
            "overlay C2 no coincide al re-verificar")

    calibracion = json.loads(RUTA_CALIBRACION.read_text(encoding="utf-8"))
    por_id = {
        str(e["event_id"]): e
        for e in calibracion["eventos_por_variante"][VARIANTE_CALIBRACION]
    }
    _exigir(len(event_ids) == 670, f"event_ids != 670: {len(event_ids)}")
    _exigir(set(event_ids) == set(por_id),
            "event_ids de predicciones no coinciden con calibracion_definitiva_s24")
    _exigir(len(vectores[base_id]) == len(event_ids), "vector BASE desalineado")
    _exigir(len(vectores[c2_id]) == len(event_ids), "vector C2 desalineado")

    eventos: list[dict[str, Any]] = []
    for indice, event_id in enumerate(event_ids):
        fila = por_id[event_id]
        eventos.append(
            {
                "event_id": event_id,
                "dataset": fila.get("dataset"),
                "escenario": fila.get("escenario"),
                "label": fila.get("label"),
                "pred_base": bool(vectores[base_id][indice]),
                "pred_c2": bool(vectores[c2_id][indice]),
            }
        )
    for nombre, clave in (("BASE", "pred_base"), ("C2", "pred_c2")):
        conteos = _conteos_desde_tabla(eventos, clave)
        esperado = CONTEOS_ESPERADOS[nombre]
        _exigir(
            all(conteos[k] == esperado[k] for k in esperado),
            f"conteos {nombre} desde vectores {conteos} != esperados {esperado}",
        )
    info_ids = {
        "config_id_base": base_id,
        "config_id_c2": c2_id,
        "overlay_base": dict(OVERLAY_BASE),
        "overlay_c2": OVERLAY_C2,
        "conteos_vector_base": _conteos_desde_tabla(eventos, "pred_base"),
        "conteos_vector_c2": _conteos_desde_tabla(eventos, "pred_c2"),
        "conteos_esperados_asserted": CONTEOS_ESPERADOS,
        "fuente_base": fuente[base_id],
        "fuente_c2": fuente[c2_id],
        "n_event_ids": len(event_ids),
    }
    return eventos, info_ids


# --------------------------------------------------------------------------
# Instrumented features from trace rows only
# --------------------------------------------------------------------------

def _clave_orden(fila: Mapping[str, Any]) -> tuple[Any, Any, str]:
    return (
        fila.get("frame_position") if fila.get("frame_position") is not None else 0,
        fila.get("timestamp_ns") if fila.get("timestamp_ns") is not None else 0,
        str(fila.get("track_id") if fila.get("track_id") is not None else ""),
    )


def _primera_traza(pares: Sequence[tuple[dict[str, Any], dict[str, Any]]]):
    if not pares:
        return None
    return min(pares, key=lambda par: _clave_orden(par[0]))


def _bloque_traza(
    fila: Mapping[str, Any], traza: Mapping[str, Any], metodo: str | None = None
) -> dict[str, Any]:
    bloque: dict[str, Any] = {
        "posicion": fila.get("frame_position"),
        "timestamp_ns": fila.get("timestamp_ns"),
        "track_id": fila.get("track_id"),
        "source": traza.get("activation_source"),
        "onset_ns": traza.get("onset_ns"),
        "candidate_start_ns": traza.get("candidate_start_ns"),
        "event_ns": traza.get("event_ns"),
        "ratios": {
            "descent_ratio": traza.get("descent_ratio"),
            "shoulder_speed_ratio": traza.get("shoulder_speed_ratio"),
            "trunk_rotation_deg": traza.get("trunk_rotation_deg"),
            "compression_ratio": traza.get("compression_ratio"),
        },
        "fired": {
            "descent": traza.get("descent_fired"),
            "shoulder_speed": traza.get("shoulder_speed_fired"),
            "trunk_rotation": traza.get("trunk_rotation_fired"),
            "compression": traza.get("compression_fired"),
            "posture_cue": traza.get("posture_cue_fired"),
        },
        "thresholds": {
            "min_descent_ratio": traza.get("min_descent_ratio"),
            "min_shoulder_speed_ratio_per_s": traza.get(
                "min_shoulder_speed_ratio_per_s"
            ),
            "min_trunk_rotation_deg": traza.get("min_trunk_rotation_deg"),
            "min_compression_ratio": traza.get("min_compression_ratio"),
            "recumbent_min_descent_ratio": traza.get(
                "recumbent_min_descent_ratio"
            ),
            "require_posture_cue": traza.get("require_posture_cue"),
        },
    }
    if metodo is not None:
        bloque["metodo"] = metodo
    return bloque


def extraer_instrumentacion_candidato(
    registros: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """CandidateTrace features from O1 trace rows (frame + track).

    Activation (global): earliest track trace with
    ``candidate_outcome == "activado"`` ordered by
    (frame_position, timestamp_ns, track_id). Fallback, only when no
    ``activado`` outcome exists anywhere: earliest track trace with a
    non-null ``activation_source``, flagged
    ``inferido_por_activation_source_sin_outcome_activado`` (the source
    persists into later outcomes of the same episode, so the earliest
    such trace is the episode start visible in the traces).

    Late candidate (precise): an activation exists AND at least one of
      (a) activation frame_position >= n_frames - 2 (frame rows), or
      (b) no present track sample after activation+1, i.e. the maximum
          frame_position over track rows <= activation_position + 1.
    """
    filas = [dict(r) for r in registros]
    frames = sorted(
        (r for r in filas if r.get("record_kind") == "frame"), key=_clave_orden
    )
    tracks = sorted(
        (r for r in filas if r.get("record_kind") == "track"), key=_clave_orden
    )
    trazas_track = [
        (r, r["fall_candidate_trace"])
        for r in tracks
        if isinstance(r.get("fall_candidate_trace"), Mapping)
    ]
    trazas_primario = [
        (r, r["fall_primario_candidate_trace"])
        for r in frames
        if isinstance(r.get("fall_primario_candidate_trace"), Mapping)
    ]

    def _conteo(pares) -> dict[str, Any]:
        contador: Counter[str] = Counter()
        sin_outcome = 0
        for _fila, traza in pares:
            outcome = traza.get("candidate_outcome")
            if outcome is None:
                sin_outcome += 1
            else:
                contador[str(outcome)] += 1
        resultado = dict(sorted(contador.items()))
        if sin_outcome:
            resultado["sin_outcome"] = sin_outcome
        return resultado

    conteo_track = _conteo(trazas_track)
    conteo_primario = _conteo(trazas_primario)

    activacion_par = _primera_traza(
        [(r, t) for r, t in trazas_track if t.get("candidate_outcome") == "activado"]
    )
    metodo_activacion = "activado" if activacion_par is not None else None
    if activacion_par is None:
        activacion_par = _primera_traza(
            [(r, t) for r, t in trazas_track if t.get("activation_source") is not None]
        )
        if activacion_par is not None:
            metodo_activacion = (
                "inferido_por_activation_source_sin_outcome_activado"
            )
    activacion_primario_par = _primera_traza(
        [(r, t) for r, t in trazas_primario if t.get("candidate_outcome") == "activado"]
    )
    confirmado_par = _primera_traza(
        [(r, t) for r, t in trazas_track if t.get("candidate_outcome") == "confirmado"]
    )

    activacion_confirmante_par = None
    if confirmado_par is not None:
        track_confirmante = confirmado_par[0].get("track_id")
        del_confirmante = [
            (r, t) for r, t in trazas_track if r.get("track_id") == track_confirmante
        ]
        activacion_confirmante_par = _primera_traza(
            [
                par for par in del_confirmante
                if par[1].get("candidate_outcome") == "activado"
            ]
        )
        if activacion_confirmante_par is None:
            activacion_confirmante_par = _primera_traza(
                [
                    par for par in del_confirmante
                    if par[1].get("activation_source") is not None
                ]
            )

    # Elapsed candidate -> confirmation (first confirmado track trace).
    elapsed_confirmacion = None
    elapsed_confirmacion_fuente = None
    if confirmado_par is not None:
        traza_conf = confirmado_par[1]
        event_ns = traza_conf.get("event_ns")
        start_ns = traza_conf.get("candidate_start_ns")
        if isinstance(event_ns, (int, float)) and isinstance(start_ns, (int, float)):
            elapsed_confirmacion = int(event_ns) - int(start_ns)
            elapsed_confirmacion_fuente = (
                "confirmado_event_ns_menos_candidate_start_ns"
            )
        elif isinstance(traza_conf.get("candidate_elapsed_ns"), (int, float)):
            elapsed_confirmacion = int(traza_conf["candidate_elapsed_ns"])
            elapsed_confirmacion_fuente = "candidate_elapsed_ns_traza_confirmado"

    elapsed_confirmados_trazas: list[int] = []
    for _fila, traza in trazas_track:
        if traza.get("candidate_outcome") != "confirmado":
            continue
        event_ns = traza.get("event_ns")
        start_ns = traza.get("candidate_start_ns")
        if isinstance(event_ns, (int, float)) and isinstance(start_ns, (int, float)):
            elapsed_confirmados_trazas.append(int(event_ns) - int(start_ns))
        elif isinstance(traza.get("candidate_elapsed_ns"), (int, float)):
            elapsed_confirmados_trazas.append(int(traza["candidate_elapsed_ns"]))

    # Elapsed candidate -> end of event + late flag.
    n_frames = len(frames)
    ultimo_ts = frames[-1].get("timestamp_ns") if frames else None
    if ultimo_ts is None and tracks:
        ultimo_ts = tracks[-1].get("timestamp_ns")
    max_pos_presente = tracks[-1].get("frame_position") if tracks else None

    bloque_activacion = None
    elapsed_al_final = None
    elapsed_al_final_fuente = None
    tardio = False
    detalle_tardio = {
        "trigger_posicion_fin_nframes_menos_2": False,
        "trigger_sin_presente_tras_activacion_mas_1": False,
        "n_frames": n_frames,
        "max_posicion_presente": max_pos_presente,
    }
    onset_fraccion = None
    if activacion_par is not None:
        fila_act, traza_act = activacion_par
        bloque_activacion = _bloque_traza(fila_act, traza_act, metodo_activacion)
        pos_act = fila_act.get("frame_position")
        start_act = traza_act.get("candidate_start_ns")
        if start_act is None:
            start_act = fila_act.get("timestamp_ns")
            elapsed_al_final_fuente = "timestamp_activacion_fallback"
        else:
            elapsed_al_final_fuente = "candidate_start_ns_traza_activacion"
        if isinstance(ultimo_ts, (int, float)) and isinstance(
            start_act, (int, float)
        ):
            elapsed_al_final = int(ultimo_ts) - int(start_act)
        if isinstance(pos_act, (int, float)):
            detalle_tardio["trigger_posicion_fin_nframes_menos_2"] = bool(
                n_frames > 0 and int(pos_act) >= n_frames - 2
            )
            detalle_tardio["trigger_sin_presente_tras_activacion_mas_1"] = bool(
                max_pos_presente is not None
                and int(max_pos_presente) <= int(pos_act) + 1
            )
            if n_frames > 1:
                onset_fraccion = float(pos_act) / float(n_frames - 1)
        tardio = bool(
            detalle_tardio["trigger_posicion_fin_nframes_menos_2"]
            or detalle_tardio["trigger_sin_presente_tras_activacion_mas_1"]
        )

    ultimo_outcome_track = (
        str(trazas_track[-1][1].get("candidate_outcome"))
        if trazas_track and trazas_track[-1][1].get("candidate_outcome") is not None
        else None
    )
    ultimo_outcome_act_track = None
    if activacion_par is not None:
        track_act = activacion_par[0].get("track_id")
        del_act = [
            t for r, t in trazas_track if r.get("track_id") == track_act
        ]
        if del_act and del_act[-1].get("candidate_outcome") is not None:
            ultimo_outcome_act_track = str(del_act[-1].get("candidate_outcome"))

    def _campo(par, clave):
        return par[1].get(clave) if par is not None else None

    detalle = {
        "activacion": bloque_activacion,
        "activacion_primario_frame": (
            _bloque_traza(*activacion_primario_par)
            if activacion_primario_par is not None
            else None
        ),
        "confirmado": (
            {
                **_bloque_traza(*confirmado_par),
                "elapsed_ns": elapsed_confirmacion,
                "elapsed_fuente": elapsed_confirmacion_fuente,
            }
            if confirmado_par is not None
            else None
        ),
        "activacion_confirmante": (
            _bloque_traza(*activacion_confirmante_par)
            if activacion_confirmante_par is not None
            else None
        ),
        "candidato_tardio_detalle": detalle_tardio,
    }
    return {
        "hay_activacion_trace": activacion_par is not None,
        "hay_activado_outcome": conteo_track.get("activado", 0) > 0,
        "activacion_metodo": metodo_activacion,
        "activacion_posicion": (
            activacion_par[0].get("frame_position") if activacion_par else None
        ),
        "activacion_timestamp_ns": (
            activacion_par[0].get("timestamp_ns") if activacion_par else None
        ),
        "activacion_track_id": (
            activacion_par[0].get("track_id") if activacion_par else None
        ),
        "activacion_source": _campo(activacion_par, "activation_source"),
        "activacion_onset_ns": _campo(activacion_par, "onset_ns"),
        "activacion_candidate_start_ns": _campo(
            activacion_par, "candidate_start_ns"
        ),
        "activacion_descent_ratio": _campo(activacion_par, "descent_ratio"),
        "activacion_shoulder_speed_ratio": _campo(
            activacion_par, "shoulder_speed_ratio"
        ),
        "activacion_trunk_rotation_deg": _campo(
            activacion_par, "trunk_rotation_deg"
        ),
        "activacion_compression_ratio": _campo(
            activacion_par, "compression_ratio"
        ),
        "activacion_descent_fired": _campo(activacion_par, "descent_fired"),
        "activacion_shoulder_speed_fired": _campo(
            activacion_par, "shoulder_speed_fired"
        ),
        "activacion_trunk_rotation_fired": _campo(
            activacion_par, "trunk_rotation_fired"
        ),
        "activacion_compression_fired": _campo(
            activacion_par, "compression_fired"
        ),
        "activacion_posture_cue_fired": _campo(
            activacion_par, "posture_cue_fired"
        ),
        "activacion_min_descent_ratio": _campo(
            activacion_par, "min_descent_ratio"
        ),
        "activacion_min_shoulder_speed_ratio_per_s": _campo(
            activacion_par, "min_shoulder_speed_ratio_per_s"
        ),
        "activacion_min_trunk_rotation_deg": _campo(
            activacion_par, "min_trunk_rotation_deg"
        ),
        "activacion_min_compression_ratio": _campo(
            activacion_par, "min_compression_ratio"
        ),
        "activacion_recumbent_min_descent_ratio": _campo(
            activacion_par, "recumbent_min_descent_ratio"
        ),
        "activacion_require_posture_cue": _campo(
            activacion_par, "require_posture_cue"
        ),
        "hay_confirmado_trace": confirmado_par is not None,
        "confirmacion_trace_track_id": (
            confirmado_par[0].get("track_id") if confirmado_par else None
        ),
        "confirmacion_trace_posicion": (
            confirmado_par[0].get("frame_position") if confirmado_par else None
        ),
        "confirmacion_trace_timestamp_ns": (
            confirmado_par[0].get("timestamp_ns") if confirmado_par else None
        ),
        "confirmacion_elapsed_ns": elapsed_confirmacion,
        "confirmacion_elapsed_fuente": elapsed_confirmacion_fuente,
        "activacion_confirmante_track_id": (
            activacion_confirmante_par[0].get("track_id")
            if activacion_confirmante_par
            else None
        ),
        "activacion_confirmante_source": _campo(
            activacion_confirmante_par, "activation_source"
        ),
        "activacion_confirmante_posicion": (
            activacion_confirmante_par[0].get("frame_position")
            if activacion_confirmante_par
            else None
        ),
        "activacion_confirmante_timestamp_ns": (
            activacion_confirmante_par[0].get("timestamp_ns")
            if activacion_confirmante_par
            else None
        ),
        "activacion_confirmante_candidate_start_ns": _campo(
            activacion_confirmante_par, "candidate_start_ns"
        ),
        "activacion_confirmante_onset_ns": _campo(
            activacion_confirmante_par, "onset_ns"
        ),
        "activacion_confirmante_descent_ratio": _campo(
            activacion_confirmante_par, "descent_ratio"
        ),
        "activacion_confirmante_shoulder_speed_ratio": _campo(
            activacion_confirmante_par, "shoulder_speed_ratio"
        ),
        "activacion_confirmante_trunk_rotation_deg": _campo(
            activacion_confirmante_par, "trunk_rotation_deg"
        ),
        "activacion_confirmante_compression_ratio": _campo(
            activacion_confirmante_par, "compression_ratio"
        ),
        "activacion_confirmante_descent_fired": _campo(
            activacion_confirmante_par, "descent_fired"
        ),
        "activacion_confirmante_shoulder_speed_fired": _campo(
            activacion_confirmante_par, "shoulder_speed_fired"
        ),
        "activacion_confirmante_trunk_rotation_fired": _campo(
            activacion_confirmante_par, "trunk_rotation_fired"
        ),
        "activacion_confirmante_compression_fired": _campo(
            activacion_confirmante_par, "compression_fired"
        ),
        "activacion_confirmante_posture_cue_fired": _campo(
            activacion_confirmante_par, "posture_cue_fired"
        ),
        "hay_caducado_trace": conteo_track.get("candidato_caducado", 0) > 0,
        "hay_recuperacion_trace": (
            conteo_track.get("recuperacion_observada", 0) > 0
        ),
        "hay_pose_no_fiable_trace": conteo_track.get("pose_no_fiable", 0) > 0,
        "conteo_outcomes_track": conteo_track,
        "conteo_outcomes_primario": conteo_primario,
        "n_trazas_track": len(trazas_track),
        "n_trazas_primario": len(trazas_primario),
        "elapsed_candidato_al_final_ns": elapsed_al_final,
        "elapsed_candidato_al_final_fuente": elapsed_al_final_fuente,
        "candidato_tardio": tardio,
        "onset_posicion_fraccion": onset_fraccion,
        "ultimo_outcome_track": ultimo_outcome_track,
        "ultimo_outcome_activacion_track": ultimo_outcome_act_track,
        "elapsed_confirmados_trazas_ns": elapsed_confirmados_trazas,
        "instrumentacion_candidato_detalle": detalle,
    }


def resumen_extendido(
    registros: Iterable[Mapping[str, Any]], lying_confirmation_ns: int
) -> dict[str, Any]:
    """O2 summary (imported ``resumen_evento``) extended with trace features."""
    filas = [dict(r) for r in registros]
    resumen = resumen_evento(filas)
    resumen.update(extraer_instrumentacion_candidato(filas))
    resumen["lying_confirmation_ns"] = int(lying_confirmation_ns)
    return resumen


# --------------------------------------------------------------------------
# FN taxonomy v2 (pure)
# --------------------------------------------------------------------------

def clasificar_fn_c2(resumen: Mapping[str, Any]) -> dict[str, Any]:
    """Primary FN cause (+ secondary flags) from an extended summary.

    Pure function of the summary dict (no cache/motor access).
    Precedence: NO_VERIFICABLE (missing fields) > A > B > C >
    D-tardio > E > D-solo-por-elapsed > NO_VERIFICABLE (fits none).
    F is only ever a secondary flag; when D and E both fit, the losing
    cause is listed under ``causas_secundarias``.
    """
    faltantes = [
        campo
        for campo in _CAMPOS_FN_REQUERIDOS
        if campo not in resumen
        or (campo in _CAMPOS_FN_BOOLEANOS and resumen.get(campo) is None)
    ]
    if faltantes or resumen.get("n_frames") in (None, 0):
        ambiguedades = [
            f"faltan_campos_verificables:{','.join(faltantes)}"
        ] if faltantes else []
        if resumen.get("n_frames") in (None, 0):
            ambiguedades.append("sin_frames_en_traza")
        return {
            "causa_primaria": "NO_VERIFICABLE",
            "causas_secundarias": [],
            "ambiguedades": ambiguedades,
            "detalle_candidato": {
                "hay_activacion_trace": resumen.get("hay_activacion_trace"),
                "hay_confirmado_trace": resumen.get("hay_confirmado_trace"),
                "fits_d_tardio": False,
                "fits_d_elapsed": False,
                "fits_e": False,
            },
        }

    secundarias: list[str] = []
    ambiguedades: list[str] = []
    if resumen["fragmentacion_probable"]:
        secundarias.append("F_fragmentacion_probable")

    hay_act = bool(resumen["hay_activacion_trace"])
    hay_conf = bool(resumen["hay_confirmado_trace"])
    fits_e = bool(
        hay_act
        and not hay_conf
        and (resumen["hay_caducado_trace"] or resumen["hay_recuperacion_trace"])
    )
    fits_d_tardio = bool(hay_act and not hay_conf and resumen["candidato_tardio"])
    elapsed = resumen.get("elapsed_candidato_al_final_ns")
    lying_conf = resumen.get("lying_confirmation_ns")
    fits_d_elapsed = bool(
        hay_act
        and not hay_conf
        and isinstance(elapsed, (int, float))
        and isinstance(lying_conf, (int, float))
        and float(elapsed) < float(lying_conf)
    )
    detalle = {
        "hay_activacion_trace": hay_act,
        "hay_confirmado_trace": hay_conf,
        "fits_d_tardio": fits_d_tardio,
        "fits_d_elapsed": fits_d_elapsed,
        "fits_e": fits_e,
        "candidato_tardio": bool(resumen["candidato_tardio"]),
        "elapsed_candidato_al_final_ns": elapsed,
        "lying_confirmation_ns": lying_conf,
    }
    if (fits_d_tardio or fits_d_elapsed) and fits_e:
        ambiguedades.append(
            "coexisten_criterios_d_y_e_primario_por_precedencia_documentada"
        )

    if not resumen["algun_raw_lying"]:
        primaria = "A_nunca_lying_raw"
        if hay_act:
            ambiguedades.append("activacion_observada_sin_lying_raw")
    elif not resumen["algun_estabilizado_lying"]:
        primaria = "B_raw_sin_estabilizar"
        if hay_act:
            ambiguedades.append(
                "activacion_observada_sin_lying_estabilizado"
            )
    elif not hay_act:
        primaria = "C_estabilizado_sin_candidato"
    elif fits_d_tardio:
        primaria = "D_candidato_tardio_sin_confirmar"
        if fits_e:
            secundarias.append("E_candidato_caducado_o_rechazado")
    elif fits_e:
        primaria = "E_candidato_caducado_o_rechazado"
        if fits_d_elapsed:
            secundarias.append("D_candidato_tardio_sin_confirmar")
    elif fits_d_elapsed:
        primaria = "D_candidato_tardio_sin_confirmar"
    else:
        primaria = "NO_VERIFICABLE"
        if hay_conf:
            ambiguedades.append(
                "confirmado_trace_any_track_en_evento_fn_c2_tabular"
            )
        elif hay_act and (elapsed is None or lying_conf is None):
            ambiguedades.append(
                "sin_elapsed_o_lying_confirmation_para_evaluar_d_por_elapsed"
            )
        else:
            ambiguedades.append(
                "activado_sin_confirmar_sin_tardanza_ni_caducidad_ni_recuperacion"
            )

    return {
        "causa_primaria": primaria,
        "causas_secundarias": secundarias,
        "ambiguedades": ambiguedades,
        "detalle_candidato": detalle,
    }


# --------------------------------------------------------------------------
# FP classification v2 (pure, descriptive only)
# --------------------------------------------------------------------------

def clasificar_fp_c2(resumen: Mapping[str, Any]) -> dict[str, Any]:
    """Descriptive FP confirmation context from the confirming track.

    Categories describe the trace-observable activation/confirmation
    pattern only; the intentional-lying labels come from the
    calibration report's ``escenario`` field and no intent is claimed
    beyond them.
    """
    escenario_original = resumen.get("escenario") or "sin_etiqueta"
    if escenario_original == "sin_caida_intencional_cama":
        intencion = "sin_caida_intencional_cama"
    elif escenario_original == "sin_caida_intencional_silla":
        intencion = "sin_caida_intencional_silla"
    else:
        intencion = "sin_etiqueta"

    track_id = resumen.get("confirmacion_trace_track_id")
    if track_id is None:
        track_id = resumen.get("confirmacion_track_id")
    fuente = resumen.get("activacion_confirmante_source")
    if fuente is None and resumen.get("activacion_track_id") == track_id:
        fuente = resumen.get("activacion_source")

    categorias: list[str] = []
    if track_id is None:
        categorias.append("NO_VERIFICABLE_sin_track_confirmante_en_trazas")
    else:
        if fuente == "recumbent":
            categorias.append("activacion_recumbent")
        elif fuente == "paired_vertical":
            categorias.append("activacion_paired_vertical")
        elif fuente == "single_vertical_cue":
            categorias.append("activacion_single_vertical_cue")
        else:
            categorias.append(
                "activacion_fuente_no_identificada_en_traza_confirmante"
            )
        if resumen.get("confirmacion_previo_erecto_estabilizado") is False:
            categorias.append("confirmacion_sin_erecto_estabilizado_previo")
        racha = resumen.get(
            "confirmacion_racha_lying_estabilizado_frames"
        )
        if isinstance(racha, (int, float)) and racha <= 1:
            categorias.append(
                "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1"
            )
        hits = resumen.get("confirmacion_hits")
        if isinstance(hits, (int, float)) and hits <= 3:
            categorias.append(
                "confirmacion_track_breve_hits_menor_o_igual_3"
            )

    return {
        "categorias": categorias,
        "escenario_intencion": intencion,
        "escenario_original": escenario_original,
        "track_confirmante": {
            "track_id": track_id,
            "criterio": resumen.get("confirmacion_criterio"),
            "posicion": resumen.get("confirmacion_posicion"),
            "timestamp_ns": resumen.get("confirmacion_timestamp_ns"),
            "fuente_activacion": fuente,
            "activacion_posicion": resumen.get(
                "activacion_confirmante_posicion"
            ),
            "activacion_timestamp_ns": resumen.get(
                "activacion_confirmante_timestamp_ns"
            ),
            "hits_en_confirmacion": resumen.get("confirmacion_hits"),
            "edad_track_ns_en_confirmacion": resumen.get(
                "confirmacion_edad_track_ns"
            ),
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
            "elapsed_candidato_a_confirmacion_ns": resumen.get(
                "confirmacion_elapsed_ns"
            ),
            "fired_en_activacion_confirmante": {
                "descent": resumen.get(
                    "activacion_confirmante_descent_fired"
                ),
                "shoulder_speed": resumen.get(
                    "activacion_confirmante_shoulder_speed_fired"
                ),
                "trunk_rotation": resumen.get(
                    "activacion_confirmante_trunk_rotation_fired"
                ),
                "compression": resumen.get(
                    "activacion_confirmante_compression_fired"
                ),
                "posture_cue": resumen.get(
                    "activacion_confirmante_posture_cue_fired"
                ),
            },
        },
    }


# --------------------------------------------------------------------------
# Replay helpers / aggregates
# --------------------------------------------------------------------------

def indice_cache_definitiva() -> dict[str, Path]:
    directorio = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    return {path.stem: path for path in sorted(directorio.rglob("*.jsonl"))}


def _resumen_desde_cache(
    ruta: Path, motor_factory, lying_confirmation_ns: int
) -> dict[str, Any]:
    header, frames = _read_event_cache(
        ruta, cache_id=CACHE_DEFINITIVA_ID, split=SPLIT
    )
    registros = list(trazar_evento(header, frames, motor_factory))
    return resumen_extendido(registros, lying_confirmation_ns)


def _mediana(valores: Iterable[Any]) -> float | None:
    limpios = [float(v) for v in valores if isinstance(v, (int, float))]
    return statistics.median(limpios) if limpios else None


def _conteos_por_grupo(items, grupo_fn, valor_fn) -> dict[str, Any]:
    anidados: dict[str, Counter] = defaultdict(Counter)
    for item in items:
        for valor in valor_fn(item):
            anidados[str(grupo_fn(item))][str(valor)] += 1
    return {
        grupo: dict(sorted(contadores.items()))
        for grupo, contadores in sorted(anidados.items())
    }


def _extracto_transicion(resumen: Mapping[str, Any]) -> dict[str, Any]:
    if resumen.get("hay_confirmado_trace"):
        outcome = "confirmado"
    elif resumen.get("ultimo_outcome_activacion_track"):
        outcome = resumen["ultimo_outcome_activacion_track"]
    elif resumen.get("hay_activacion_trace"):
        outcome = resumen.get("ultimo_outcome_track")
    else:
        outcome = "sin_activacion"
    return {
        "predicho_primario": bool(resumen.get("predicho_primario")),
        "activacion_posicion": resumen.get("activacion_posicion"),
        "activacion_timestamp_ns": resumen.get("activacion_timestamp_ns"),
        "activacion_source": resumen.get("activacion_source"),
        "activacion_metodo": resumen.get("activacion_metodo"),
        "hay_confirmado_trace": bool(resumen.get("hay_confirmado_trace")),
        "outcome": outcome,
        "conteo_outcomes_track": resumen.get("conteo_outcomes_track"),
    }


def main() -> int:
    eventos_tabla, info_ids = cargar_tabla_c2()
    seleccion, info_seleccion = construir_seleccion_c2(
        eventos_tabla, objetivo_controles=40
    )
    indice = indice_cache_definitiva()
    faltantes_cache = [
        e["event_id"] for e in seleccion if e["event_id"] not in indice
    ]
    if faltantes_cache:
        raise FileNotFoundError(
            f"eventos seleccionados ausentes de la cache definitiva: "
            f"{faltantes_cache}"
        )

    # C2 settings are obtained only through the default visor factory.
    motor_c2 = crear_motor_prueba()
    settings_c2 = motor_c2._settings  # same private access as repo tests
    lying_confirmation_c2 = int(settings_c2.fall.lying_confirmation_ns)

    base_settings = load_shadow_rule_settings(SNAPSHOT_BASE_PATH)
    lying_confirmation_base = int(base_settings.fall.lying_confirmation_ns)

    def fabrica_base() -> ShadowRuleEngine:
        return ShadowRuleEngine(settings=base_settings)

    resumenes_c2: dict[str, dict[str, Any]] = {}
    eventos_salida: list[dict[str, Any]] = []
    discrepancias_replay: list[str] = []
    for evento in seleccion:
        event_id = str(evento["event_id"])
        resumen = _resumen_desde_cache(
            indice[event_id], crear_motor_prueba, lying_confirmation_c2
        )
        resumen["escenario"] = evento.get("escenario")
        resumenes_c2[event_id] = resumen
        if bool(resumen.get("predicho_primario")) != bool(
            evento["pred_c2_tabular"]
        ):
            discrepancias_replay.append(event_id)
        entrada: dict[str, Any] = {
            "event_id": event_id,
            "dataset": evento.get("dataset"),
            "escenario": evento.get("escenario"),
            "label": evento.get("label"),
            "clase_s26": evento["clase_s26"],
            "muestreo": evento.get("muestreo"),
            "pred_c2_tabular": bool(evento["pred_c2_tabular"]),
            "pred_base_tabular": bool(evento["pred_base_tabular"]),
            "transicion_base_c2": evento.get("transicion_base_c2"),
            "es_recuperado_fnbase_tpc2": bool(
                evento.get("es_recuperado_fnbase_tpc2")
            ),
            "es_empeorado_tpbase_fnc2": bool(
                evento.get("es_empeorado_tpbase_fnc2")
            ),
            "banda_span": banda_span(resumen.get("duracion_s")),
            "resumen": resumen,
            "clasificacion_fn": None,
            "clasificacion_fp": None,
        }
        if evento["clase_s26"] == "FN_C2":
            entrada["clasificacion_fn"] = clasificar_fn_c2(resumen)
        elif evento["clase_s26"] == "FP_C2":
            entrada["clasificacion_fp"] = clasificar_fp_c2(resumen)
        eventos_salida.append(entrada)

    # BASE replay of the transition events (onset comparison only).
    transiciones = info_seleccion["transiciones"]
    ids_transicion = [
        *transiciones["empeorados_tpbase_fnc2"],
        *transiciones["recuperados_fnbase_tpc2"],
    ]
    comparacion: list[dict[str, Any]] = []
    for event_id in ids_transicion:
        resumen_base_eng = _resumen_desde_cache(
            indice[event_id], fabrica_base, lying_confirmation_base
        )
        resumen_base_eng["escenario"] = next(
            (
                e.get("escenario")
                for e in eventos_tabla
                if e["event_id"] == event_id
            ),
            None,
        )
        extracto_base = _extracto_transicion(resumen_base_eng)
        extracto_c2 = _extracto_transicion(resumenes_c2[event_id])
        pos_base = extracto_base["activacion_posicion"]
        pos_c2 = extracto_c2["activacion_posicion"]
        delta = (
            int(pos_c2) - int(pos_base)
            if isinstance(pos_base, (int, float))
            and isinstance(pos_c2, (int, float))
            else None
        )
        comparacion.append(
            {
                "event_id": event_id,
                "transicion": (
                    "empeorado_TPbase_FNc2"
                    if event_id in transiciones["empeorados_tpbase_fnc2"]
                    else "recuperado_FNbase_TPc2"
                ),
                "base": extracto_base,
                "c2": extracto_c2,
                "delta_activacion_posicion_c2_menos_base": delta,
            }
        )

    filas_fn = [e for e in eventos_salida if e["clase_s26"] == "FN_C2"]
    filas_fp = [e for e in eventos_salida if e["clase_s26"] == "FP_C2"]
    resumenes_por_clase = {
        clase: [e["resumen"] for e in eventos_salida if e["clase_s26"] == clase]
        for clase in ("FN_C2", "FP_C2", "TP_control", "TN_control")
    }

    def _mediana_control(resumenes):
        return {
            "n_eventos": len(resumenes),
            "n_con_activacion": sum(
                1 for r in resumenes if r.get("hay_activacion_trace")
            ),
            "n_confirmados_trace": sum(
                1 for r in resumenes if r.get("hay_confirmado_trace")
            ),
            "mediana_onset_posicion_fraccion": _mediana(
                r.get("onset_posicion_fraccion") for r in resumenes
            ),
            "mediana_elapsed_candidato_a_confirmacion_ns": _mediana(
                r.get("confirmacion_elapsed_ns") for r in resumenes
            ),
            "mediana_longest_estabilizado_frames": _mediana(
                r.get("estabilizado_lying_longest_frames") for r in resumenes
            ),
            "mediana_longest_estabilizado_ns": _mediana(
                r.get("estabilizado_lying_longest_ns") for r in resumenes
            ),
        }

    filas_cama_silla_fn = [
        e for e in filas_fn if e.get("escenario") in ESCENARIOS_CAMA_SILLA
    ]
    pares_fuente = Counter(
        f"{fila['base']['activacion_source'] or 'sin_activacion'}"
        f"->{fila['c2']['activacion_source'] or 'sin_activacion'}"
        for fila in comparacion
    )
    deltas = [
        fila["delta_activacion_posicion_c2_menos_base"]
        for fila in comparacion
        if fila["delta_activacion_posicion_c2_menos_base"] is not None
    ]
    elapsed_todas = [
        int(v)
        for e in eventos_salida
        for v in (e["resumen"].get("elapsed_confirmados_trazas_ns") or [])
    ]

    def _fuente_fp(entrada) -> str:
        fuente = entrada["clasificacion_fp"]["track_confirmante"][
            "fuente_activacion"
        ]
        return str(fuente) if fuente is not None else "sin_fuente"

    agregados = {
        "fn_por_causa": dict(
            sorted(
                Counter(
                    e["clasificacion_fn"]["causa_primaria"] for e in filas_fn
                ).items()
            )
        ),
        "fn_por_causa_por_dataset": _conteos_por_grupo(
            filas_fn,
            lambda e: e.get("dataset"),
            lambda e: [e["clasificacion_fn"]["causa_primaria"]],
        ),
        "fn_por_causa_por_escenario": _conteos_por_grupo(
            filas_fn,
            lambda e: e.get("escenario"),
            lambda e: [e["clasificacion_fn"]["causa_primaria"]],
        ),
        "fn_cama_silla": {
            "escenarios": sorted(ESCENARIOS_CAMA_SILLA),
            "n_fn": len(filas_cama_silla_fn),
            "por_causa": dict(
                sorted(
                    Counter(
                        e["clasificacion_fn"]["causa_primaria"]
                        for e in filas_cama_silla_fn
                    ).items()
                )
            ),
            "event_ids": [e["event_id"] for e in filas_cama_silla_fn],
        },
        "fn_flags_secundarios": dict(
            sorted(
                Counter(
                    flag
                    for e in filas_fn
                    for flag in e["clasificacion_fn"]["causas_secundarias"]
                ).items()
            )
        ),
        "fn_por_fuente_activacion": dict(
            sorted(
                Counter(
                    str(e["resumen"].get("activacion_source") or "sin_fuente")
                    for e in filas_fn
                ).items()
            )
        ),
        "fn_no_verificables": sum(
            1
            for e in filas_fn
            if e["clasificacion_fn"]["causa_primaria"] == "NO_VERIFICABLE"
        ),
        "fp_por_fuente_activacion_confirmante": dict(
            sorted(Counter(_fuente_fp(e) for e in filas_fp).items())
        ),
        "fp_por_fuente_por_dataset": _conteos_por_grupo(
            filas_fp, lambda e: e.get("dataset"), lambda e: [_fuente_fp(e)]
        ),
        "fp_por_categoria": dict(
            sorted(
                Counter(
                    cat
                    for e in filas_fp
                    for cat in e["clasificacion_fp"]["categorias"]
                ).items()
            )
        ),
        "fp_por_escenario_intencion": dict(
            sorted(
                Counter(
                    e["clasificacion_fp"]["escenario_intencion"]
                    for e in filas_fp
                ).items()
            )
        ),
        "controles_medianas": {
            "TP_control": _mediana_control(resumenes_por_clase["TP_control"]),
            "TN_control": _mediana_control(resumenes_por_clase["TN_control"]),
        },
        "transiciones_base_c2_agregados": {
            "n_recuperados": len(transiciones["recuperados_fnbase_tpc2"]),
            "n_empeorados": len(transiciones["empeorados_tpbase_fnc2"]),
            "pares_fuente_activacion_base_c2": dict(
                sorted(pares_fuente.items())
            ),
            "n_ambas_con_activacion": len(deltas),
            "delta_activacion_posicion_mediana": _mediana(deltas),
            "delta_activacion_posicion_min": min(deltas) if deltas else None,
            "delta_activacion_posicion_max": max(deltas) if deltas else None,
            "n_base_sin_confirmar_c2_confirmado": sum(
                1
                for fila in comparacion
                if not fila["base"]["hay_confirmado_trace"]
                and fila["c2"]["hay_confirmado_trace"]
            ),
            "n_base_confirmado_c2_sin_confirmar": sum(
                1
                for fila in comparacion
                if fila["base"]["hay_confirmado_trace"]
                and not fila["c2"]["hay_confirmado_trace"]
            ),
        },
        "confirmacion_elapsed_global_c2_seleccion": {
            "n_trazas_confirmado": len(elapsed_todas),
            "min_ns": min(elapsed_todas) if elapsed_todas else None,
            "mediana_ns": _mediana(elapsed_todas),
            "max_ns": max(elapsed_todas) if elapsed_todas else None,
            "min_mayor_o_igual_125ms": (
                bool(elapsed_todas) and min(elapsed_todas) >= 125_000_000
            ),
            "nota": (
                "Elapsed candidato->confirmacion por traza confirmado de "
                "track en los eventos seleccionados replayados con C2; "
                "la rejilla de muestreo es 125 ms a 8 FPS."
            ),
        },
    }

    ambiguos: list[dict[str, Any]] = []
    for e in filas_fn:
        clasif = e["clasificacion_fn"]
        if (
            clasif["ambiguedades"]
            or clasif["causas_secundarias"]
            or clasif["causa_primaria"] == "NO_VERIFICABLE"
        ):
            ambiguos.append(
                {
                    "event_id": e["event_id"],
                    "clase_s26": e["clase_s26"],
                    "dataset": e["dataset"],
                    "escenario": e["escenario"],
                    "causa_primaria_fn": clasif["causa_primaria"],
                    "causas_secundarias": clasif["causas_secundarias"],
                    "ambiguedades": clasif["ambiguedades"],
                }
            )
    for e in filas_fp:
        categorias = e["clasificacion_fp"]["categorias"]
        if any(c.startswith("NO_VERIFICABLE") for c in categorias):
            ambiguos.append(
                {
                    "event_id": e["event_id"],
                    "clase_s26": e["clase_s26"],
                    "dataset": e["dataset"],
                    "escenario": e["escenario"],
                    "categorias_fp": categorias,
                    "ambiguedades": [
                        "fp_sin_track_confirmante_en_trazas_no_verificable"
                    ],
                }
            )

    salida = {
        "schema_version": 1,
        "tarea": (
            "S26/T50 Oleada 5: diagnostico causal repetido bajo C2 con "
            "CandidateTrace (41 FN + 47 FP + controles TP/TN)"
        ),
        "cache_definitiva_id": CACHE_DEFINITIVA_ID,
        "split": SPLIT,
        "metadata": {
            "descripcion": (
                "Seleccion tabular desde predicciones_por_config_s24.json "
                "(orden metadata.event_ids) con etiquetas unidas por "
                "event_id desde calibracion_definitiva_s24.json "
                f"(variante {VARIANTE_CALIBRACION}); configs identificadas "
                "por overlay exacto en fuente_por_config y verificadas "
                "contra los ids conocidos; conteos asertados desde los "
                "vectores. Replay C2 con la fabrica por defecto del visor "
                "(crear_motor_prueba) via trazar_evento sobre la cache "
                "definitiva train, en memoria, sin replays de la cache "
                "provisional. Transiciones BASE->C2 replayadas ademas con "
                "el snapshot BASE. Resumenes: resumen_evento O2 importado "
                "extendido con campos CandidateTrace de las trazas."
            ),
            "fuentes_tabulares": {
                "predicciones": str(RUTA_PREDICCIONES.relative_to(ROOT)),
                "calibracion": str(RUTA_CALIBRACION.relative_to(ROOT)),
                "variante_calibracion": VARIANTE_CALIBRACION,
            },
            "identificacion_configs": info_ids,
            "fabrica_c2": (
                "crear_motor_prueba (visor, multi-track) via trazar_evento; "
                "configs/visor_prueba.json nunca leido directamente"
            ),
            "fabrica_base_transiciones": (
                "ShadowRuleEngine(settings=load_shadow_rule_settings("
                "configs/visor_base_definitivo.json)) via trazar_evento"
            ),
            "c2_settings_relevantes_desde_fabrica": {
                "lying_trunk_min_deg": settings_c2.posture.lying_trunk_min_deg,
                "lying_bbox_aspect_min": settings_c2.posture.lying_bbox_aspect_min,
                "min_motion_window_ns": settings_c2.fall.min_motion_window_ns,
                "lying_confirmation_ns": lying_confirmation_c2,
            },
            "base_snapshot_settings_relevantes": {
                "lying_trunk_min_deg": base_settings.posture.lying_trunk_min_deg,
                "lying_bbox_aspect_min": base_settings.posture.lying_bbox_aspect_min,
                "min_motion_window_ns": base_settings.fall.min_motion_window_ns,
                "lying_confirmation_ns": lying_confirmation_base,
            },
            "seleccion": {
                "regla": (
                    "Censo FN_C2 (label fall, pred C2 false) y FP_C2 "
                    "(label not_fallen, pred C2 true) desde los vectores; "
                    "controles TP/TN con seleccionar_controles O2 "
                    "(estratificado por dataset, cuota proporcional, "
                    "stride fijo floor(i*n_dataset/cuota) sobre event_ids "
                    "ordenados, objetivo 40/clase); recuperados "
                    "BASE->C2 forzados en TP_control si el stride no los "
                    "captura. Mixed excluidos."
                ),
                "conteos_por_clase": info_seleccion["conteos_por_clase"],
                "conteos_tabulares": info_seleccion["conteos_tabulares"],
                "transiciones_base_c2": info_seleccion["transiciones"],
            },
            "definiciones_caracteristicas": {
                "predicho_primario": "Algun frame con fall_primario_evento=true (criterio tabular C2).",
                "predicho_any_track": "Algun track CONFIRMED / fall_event_ns no nulo (resumen O2).",
                "activacion": (
                    "Primera traza de track (orden frame_position, "
                    "timestamp_ns, track_id) con candidate_outcome "
                    "'activado'; si no existe ninguno, primera traza con "
                    "activation_source no nulo flagged como inferida. "
                    "Campos de esa traza: posicion/timestamp/track, "
                    "source, onset/candidate_start, ratios y fired de "
                    "descent/shoulder_speed/trunk_rotation/compression/"
                    "posture_cue, y thresholds snapshot (min_* / "
                    "recumbent_min_descent_ratio / require_posture_cue)."
                ),
                "activacion_confirmante": (
                    "Primera traza 'activado' (fallback: primera con "
                    "source) del track de la primera traza 'confirmado' "
                    "de track; base de la clasificacion FP v2."
                ),
                "elapsed_candidato_a_confirmacion": (
                    "event_ns - candidate_start_ns de la primera traza "
                    "confirmado de track (fallback documentado: "
                    "candidate_elapsed_ns de esa traza)."
                ),
                "elapsed_candidato_al_final": (
                    "ultimo_timestamp_ns del evento menos "
                    "candidate_start_ns de la traza de activacion "
                    "(fallback: timestamp de activacion)."
                ),
                "lying_confirmation_ns": (
                    "NO es campo de CandidateTrace: valor de los "
                    "settings del motor del replay (C2 via "
                    "crear_motor_prueba; BASE via el objeto de settings "
                    "del snapshot), almacenado por resumen y usado solo "
                    "en la rama D-por-elapsed."
                ),
                "candidato_tardio": (
                    "Activacion existe Y (activacion_posicion >= "
                    "n_frames-2 O max_posicion_presente <= "
                    "activacion_posicion+1, es decir sin muestra "
                    "presente de track en posiciones >= activacion+2)."
                ),
                "onset_posicion_fraccion": "activacion_posicion / (n_frames-1) si n_frames>1.",
                "conteo_outcomes": (
                    "Contadores de candidate_outcome sobre trazas de "
                    "track (y, aparte, sobre fall_primario_candidate_"
                    "trace): activado, candidato_en_curso, confirmado, "
                    "candidato_caducado, recuperacion_observada, "
                    "pose_no_fiable y cualquier otro presente."
                ),
                "runs_lying": "Runs del resumen O2 importado (raw y estabilizado por track).",
            },
            "taxonomia_fn_v2": TAXONOMIA_FN_C2,
            "precedencia_fn_v2": PRECEDENCIA_FN_C2,
            "taxonomia_fp_v2": {
                "nota": (
                    "Categorias descriptivas del patron observable en "
                    "trazas del track confirmante (fuente de activacion, "
                    "erecto previo estabilizado, racha LYING estabilizada "
                    "e hits en confirmacion); la intencion solo refleja "
                    "la etiqueta escenario del informe de calibracion."
                ),
                "categorias": [
                    "activacion_recumbent",
                    "activacion_paired_vertical",
                    "activacion_single_vertical_cue",
                    "activacion_fuente_no_identificada_en_traza_confirmante",
                    "confirmacion_sin_erecto_estabilizado_previo",
                    "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1",
                    "confirmacion_track_breve_hits_menor_o_igual_3",
                    "NO_VERIFICABLE_sin_track_confirmante_en_trazas",
                ],
            },
            "verificacion_replay": {
                "n_eventos_seleccionados": len(eventos_salida),
                "n_predicho_primario_coincide_tabular_c2": (
                    len(eventos_salida) - len(discrepancias_replay)
                ),
                "discrepancias_event_ids": discrepancias_replay,
            },
        },
        "eventos": eventos_salida,
        "agregados": agregados,
        "transiciones_base_c2": {
            "recuperados_fnbase_tpc2": transiciones[
                "recuperados_fnbase_tpc2"
            ],
            "empeorados_tpbase_fnc2": transiciones["empeorados_tpbase_fnc2"],
            "comparacion": comparacion,
        },
        "eventos_ambiguos_revision_visual": ambiguos,
        "limitaciones": [
            "La activacion se lee de trazas de track visibles: tracks ausentes no emiten update y un candidato preservado en un hueco reaparece con su onset intacto (ceguera ya documentada en CandidateTrace).",
            "CandidateTrace no incluye lying_confirmation_ns: la rama D-por-elapsed usa el valor de settings del motor replayado (documentado); si el campo faltara en un resumen sintetico, el evento es NO_VERIFICABLE.",
            "pose_no_fiable no clasifica por si solo como E: E exige traza candidato_caducado o recuperacion_observada (definicion v2 del encargo).",
            "F y el descenso O2 siguen siendo heuristicas derivadas: coincidencia temporal, no causalidad demostrada.",
            "Los controles TP/TN son muestra (~40/clase mas forzados recuperados); FN/FP C2 son censo tabular (41/47).",
            "La intencion en FP es solo la etiqueta escenario de calibracion; no se afirma intencion mas alla de ella.",
            "Sin revision visual Playwright en este worker: los ambiguos quedan listados para el padre.",
        ],
    }

    RUTA_SALIDA.parent.mkdir(parents=True, exist_ok=True)
    RUTA_SALIDA.write_text(
        json.dumps(salida, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"S26/T50 diagnostico C2: eventos={len(eventos_salida)} "
        f"(FN_C2={len(filas_fn)} FP_C2={len(filas_fp)} "
        f"TP_control={len(resumenes_por_clase['TP_control'])} "
        f"TN_control={len(resumenes_por_clase['TN_control'])})"
    )
    print(f"Configs por overlay: BASE={info_ids['config_id_base'][:8]} "
          f"C2={info_ids['config_id_c2'][:8]} conteos_vector asertados OK")
    print(f"FN por causa: {agregados['fn_por_causa']}")
    print(f"FN flags secundarios: {agregados['fn_flags_secundarios']}")
    print(f"FN cama/silla (caida_desde_cama/silla): "
          f"n={agregados['fn_cama_silla']['n_fn']} "
          f"por_causa={agregados['fn_cama_silla']['por_causa']}")
    print(f"FP por fuente activacion confirmante: "
          f"{agregados['fp_por_fuente_activacion_confirmante']}")
    print(f"FP por categoria: {agregados['fp_por_categoria']}")
    for clase in ("TP_control", "TN_control"):
        m = agregados["controles_medianas"][clase]
        print(
            f"{clase}: mediana_onset_fraccion={m['mediana_onset_posicion_fraccion']} "
            f"mediana_elapsed_confirmacion_ns={m['mediana_elapsed_candidato_a_confirmacion_ns']} "
            f"mediana_longest_estab_frames={m['mediana_longest_estabilizado_frames']}"
        )
    t = agregados["transiciones_base_c2_agregados"]
    print(
        f"Transiciones BASE->C2: recuperados={t['n_recuperados']} "
        f"empeorados={t['n_empeorados']} pares_fuente={t['pares_fuente_activacion_base_c2']} "
        f"delta_activacion_mediana={t['delta_activacion_posicion_mediana']}"
    )
    for fila in comparacion:
        print(
            f"  {fila['event_id']} [{fila['transicion']}] "
            f"base_pos={fila['base']['activacion_posicion']}/"
            f"{fila['base']['activacion_source']}/confirmado={fila['base']['hay_confirmado_trace']} "
            f"c2_pos={fila['c2']['activacion_posicion']}/"
            f"{fila['c2']['activacion_source']}/confirmado={fila['c2']['hay_confirmado_trace']} "
            f"delta={fila['delta_activacion_posicion_c2_menos_base']}"
        )
    g = agregados["confirmacion_elapsed_global_c2_seleccion"]
    print(f"Confirmacion elapsed (trazas confirmado seleccion): "
          f"n={g['n_trazas_confirmado']} min_ns={g['min_ns']} "
          f"mediana_ns={g['mediana_ns']} min>=125ms={g['min_mayor_o_igual_125ms']}")
    print(f"Ambiguos para revision visual: {len(ambiguos)} "
          f"{[a['event_id'] for a in ambiguos]}")
    print(f"Verificacion replay primario vs tabular C2: "
          f"{len(eventos_salida) - len(discrepancias_replay)}/"
          f"{len(eventos_salida)} coinciden discrepancias={discrepancias_replay}")
    print(f"Salida: {RUTA_SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
