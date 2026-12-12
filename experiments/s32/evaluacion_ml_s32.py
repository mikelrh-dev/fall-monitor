"""S32 F0/F1: evaluación anidada agrupada de ML clásico sobre ventanas causales.

Protocolo predeclarado (odd/tasks/fall-rule-engine-s32.md, S4; plan previo en
docs/INFORME_PROGRESO.md «S32-F0/F1»):

* Extracción de solo lectura desde la caché definitiva de train (670 eventos)
  vía glue existente (``evaluar_reglas_cacheadas._read_event_cache`` /
  ``_detection_from_record``) y el motor del visor C2
  (``motor_prueba.crear_motor_prueba``). El patrón de construcción por track
  replica ``experiments/s25_motor/trazar_cache_tracks.trazar_evento``
  (update del motor fotograma a fotograma -> ``track.detection``,
  ``track.continuous``, ``track.hits``); no existe ``adaptar_errores.py`` en
  este HEAD. Los eventos ``mixed`` se excluyen de la parte binaria y se
  contabilizan.
* Ventanas causales 2/4/8 s (``ventanas.generar_ventanas``, paso 1,0 s,
  min_obs 3); las características de cada ventana se extraen con
  ``caracteristicas.extraer_caracteristicas_track`` sobre las observaciones
  de la ventana (mismo camino que ``ventanas.extraer_filas_ventanas``).
* Etiqueta débil = etiqueta de evento (MIL). Score de evento = máximo de
  score de ventana (``clasificadores.agregar_puntuaciones_evento``).
* Outer GroupKFold(5) por grupos G1 de cabecera sobre eventos; CV interna
  GroupKFold(3); umbral por fold interno maximizando F2 (desempate:
  precisión, luego umbral mayor). Modelos por ``crear_modelo`` con
  ``n_jobs=1``.
* Modos: independiente (ML), cascada (reglas AND ML), complemento
  (reglas OR ML), con reglas = c8gap+trunk20 (payload S29, alineado por
  event_id).
* Puerta vs C2: G1/G2 con ``discordantes`` y ``bootstrap_por_grupos`` de
  ``s25_motor.validacion_agrupada_o5`` (semilla del módulo): FP agrupados
  <= 60, ganancia neta de TP >= 8 y límite inferior del IC95 del delta de
  recall > 0.

Solo escribe en ``experiments/s32/salidas/``. Nada se integra en ``src/``.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import os
import sys
import time
from pathlib import Path

# CPU acotada: un hilo BLAS/OpenMP antes de importar numpy/sklearn.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT / "src", ROOT / "scripts", ROOT / "experiments"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import numpy as np  # noqa: E402

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402
from motor_prueba import CONFIG_PATH as VISOR_CONFIG_PATH  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402
from s25_motor.validacion_agrupada_o5 import (  # noqa: E402
    SEMILLA,
    bootstrap_por_grupos,
    clave_g2,
    discordantes,
)
from temporal_classifier.caracteristicas import (  # noqa: E402
    ObservacionPose,
    extraer_caracteristicas_track,
)
from temporal_classifier.clasificadores import (  # noqa: E402
    agregar_puntuaciones_evento,
    comprobar_sin_fugas,
    crear_modelo,
    metricas_evento,
)
from temporal_classifier.ventanas import generar_ventanas  # noqa: E402


# ---------------------------------------------------------------------------
# Constantes del protocolo
# ---------------------------------------------------------------------------

CACHE_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
N_EVENTOS_CACHE = 670

SALIDA_JSON = ROOT / "experiments" / "s32" / "salidas" / "evaluacion_ml_s32.json"
SALIDA_CSV = ROOT / "experiments" / "s32" / "salidas" / "evaluacion_ml_s32.csv"
REGLAS_S29 = ROOT / "experiments" / "s29" / "salidas" / "recalibracion_s29.json"

DURACIONES_S = (2.0, 4.0, 8.0)
PASO_S_DEFECTO = 1.0
MIN_OBS = 3
MODELOS = ("logistica", "random_forest", "xgboost")
CONJUNTOS_DURACION = {
    "todas": None,
    "8s": (8.0,),
    "2s": (2.0,),
}
MODOS = ("independiente", "cascada", "complemento")
SEMILLA_MODELOS = 42
N_SPLITS_EXTERNO = 5
N_SPLITS_INTERNO = 3
N_RESAMPLES_PUERTA = 2000
FP_PRESUPUESTO = 60
NET_TP_MINIMO = 8
TIEMPO_MAX_ENTRENAMIENTO_S = 25 * 60


# ---------------------------------------------------------------------------
# Helpers puros
# ---------------------------------------------------------------------------

def asignar_folds_externos(eventos, n_splits=N_SPLITS_EXTERNO):
    """GroupKFold determinista sobre EVENTOS por grupo G1.

    ``eventos`` es una secuencia de dicts con ``event_id``, ``group`` y
    ``label``. Devuelve una lista de folds con listas de event_id en
    ``train``/``test``. Las ventanas heredan el fold de su evento.
    """
    from sklearn.model_selection import GroupKFold

    ordenados = sorted(eventos, key=lambda e: e["event_id"])
    ids = [e["event_id"] for e in ordenados]
    grupos = [e["group"] for e in ordenados]
    y = [1 if e["label"] == "fall" else 0 for e in ordenados]
    divisor = GroupKFold(n_splits=n_splits)
    folds = []
    for indice, (idx_train, idx_test) in enumerate(
        divisor.split(np.zeros(len(ids)), y, grupos)
    ):
        folds.append(
            {
                "fold": indice,
                "train": [ids[i] for i in idx_train],
                "test": [ids[i] for i in idx_test],
            }
        )
    return folds


def verificar_folds_sin_fugas(folds, grupos_g1, claves_g2):
    """Comprueba que ningún evento ni grupo G1 cruza train/test de un fold.

    Usa la guardia existente ``comprobar_sin_fugas``. Los solapes de G2 se
    reportan (limitación conocida de un split definido por G1), no lanzan.
    """
    informe = {"n_folds": len(folds), "solapes_g2": [], "folds": []}
    for fold in folds:
        train = list(fold["train"])
        test = list(fold["test"])
        repetidos = set(train) & set(test)
        if repetidos:
            raise ValueError(
                "fuga de eventos entre train y test: "
                + ", ".join(sorted(repetidos)[:5])
            )
        comprobar_sin_fugas(
            [grupos_g1[e] for e in train], [grupos_g1[e] for e in test]
        )
        solape_g2 = sorted(
            {claves_g2[e] for e in train} & {claves_g2[e] for e in test}
        )
        if solape_g2:
            informe["solapes_g2"].append(
                {"fold": fold["fold"], "claves": solape_g2}
            )
        informe["folds"].append(
            {
                "fold": fold["fold"],
                "n_eventos_train": len(train),
                "n_eventos_test": len(test),
                "n_grupos_g1_train": len({grupos_g1[e] for e in train}),
                "n_grupos_g1_test": len({grupos_g1[e] for e in test}),
                "n_grupos_g2_train": len({claves_g2[e] for e in train}),
                "n_grupos_g2_test": len({claves_g2[e] for e in test}),
            }
        )
    return informe


def clave_orden_umbral(metricas, umbral):
    """Clave de selección: F2, luego precisión, luego umbral mayor."""
    return (float(metricas["f2"]), float(metricas["precision"]), float(umbral))


def seleccionar_umbral(scores, y_true):
    """Umbral que maximiza F2 (positivo si score >= umbral).

    Requiere las dos clases; el llamador gestiona el fallback 0,5.
    """
    puntuaciones = [float(s) for s in scores]
    etiquetas = [int(v) for v in y_true]
    if len(set(etiquetas)) < 2:
        raise ValueError("seleccionar_umbral requiere las dos clases")
    mejor = None
    for umbral in sorted(set(puntuaciones)):
        prediccion = [1 if s >= umbral else 0 for s in puntuaciones]
        metricas = metricas_evento(etiquetas, prediccion)
        clave = clave_orden_umbral(metricas, umbral)
        if mejor is None or clave > mejor[0]:
            mejor = (clave, umbral, metricas)
    return {
        "umbral": float(mejor[1]),
        "f2": float(mejor[2]["f2"]),
        "precision": float(mejor[2]["precision"]),
        "recall": float(mejor[2]["recall"]),
    }


def puntuar_eventos(event_ids, scores, eventos, duraciones=None, filtro_duracion=None):
    """Score máximo por evento (MIL); sin ventanas el evento puntúa 0,0.

    ``filtro_duracion`` restringe a un conjunto de duraciones (p. ej. solo
    8 s) sin reentrenar: se deriva de las mismas puntuaciones de ventana.
    """
    if duraciones is None:
        duraciones = [None] * len(event_ids)
    agrupadas = defaultdict(list)
    for event_id, score, duracion in zip(event_ids, scores, duraciones):
        if filtro_duracion is not None and duracion not in filtro_duracion:
            continue
        agrupadas[event_id].append(float(score))
    agregadas = agregar_puntuaciones_evento(dict(agrupadas), metodo="max")
    return {evento: float(agregadas.get(evento, 0.0)) for evento in eventos}


def combinar_modo(reglas, ml, modo):
    """Combina la predicción de reglas y la del clasificador según el modo."""
    if modo == "independiente":
        return bool(ml)
    if modo == "cascada":
        return bool(reglas) and bool(ml)
    if modo == "complemento":
        return bool(reglas) or bool(ml)
    raise ValueError(f"modo desconocido: {modo!r}")


def alinear_por_evento(ids_ref, valores_ref, ids_objetivo):
    """Reordena ``valores_ref`` según ``ids_objetivo`` (join por event_id).

    Falla si la referencia tiene ids duplicados o si algún id objetivo no
    existe en la referencia. Los ids de referencia sobrantes se ignoran
    (p. ej. ``mixed`` excluidos de la parte binaria); el llamador verifica
    la igualdad del conjunto completo antes de filtrar.
    """
    mapa = dict(zip(ids_ref, valores_ref))
    if len(mapa) != len(ids_ref):
        raise ValueError("la referencia contiene event_id duplicados")
    faltan = [e for e in ids_objetivo if e not in mapa]
    if faltan:
        raise ValueError(
            "event_id ausentes en la referencia: " + ", ".join(faltan[:5])
        )
    return [mapa[e] for e in ids_objetivo]


def evaluar_puerta(nombre_agrupacion, y_true, pred, baseline, grupos, n_resamples=N_RESAMPLES_PUERTA):
    """Puerta S25 vs C2: FP<=60, ganancia neta TP>=8, IC95 recall-delta > 0."""
    y_bool = [bool(v) for v in y_true]
    pred_bool = [bool(v) for v in pred]
    base_bool = [bool(v) for v in baseline]
    indices = list(range(len(y_bool)))
    disc = discordantes(y_bool, pred_bool, base_bool, indices)
    boot = bootstrap_por_grupos(
        grupos,
        y_bool,
        pred_bool,
        base_bool,
        indices,
        n_resamples=n_resamples,
        semilla=SEMILLA,
    )
    fp_agrupados = sum(1 for y, p in zip(y_bool, pred_bool) if not y and p)
    ci = boot.get("ci95_delta_recall") or [None, None]
    ci_lo = ci[0]
    criterios = {
        "fp_pooled_le_60": {
            "valor": fp_agrupados,
            "umbral": "<= 60",
            "pasa": fp_agrupados <= FP_PRESUPUESTO,
        },
        "net_tp_gain_ge_8": {
            "valor": disc["net_tp_gain"],
            "umbral": ">= 8",
            "pasa": disc["net_tp_gain"] >= NET_TP_MINIMO,
        },
        "ci95_recall_delta_lo_gt_0": {
            "valor_limite_inferior": ci_lo,
            "umbral": "> 0",
            "pasa": ci_lo is not None and ci_lo > 0,
        },
    }
    return {
        "agrupacion": nombre_agrupacion,
        "discordantes_vs_c2": disc,
        "bootstrap_grupos": boot,
        "criterios": criterios,
        "pasa": all(c["pasa"] for c in criterios.values()),
    }


# ---------------------------------------------------------------------------
# Extracción desde caché (solo lectura)
# ---------------------------------------------------------------------------

def _observaciones_por_track(header, frames):
    """Replica el patrón de trazar_evento: motor C2 -> ObservacionPose por track."""
    event_id = str(header["event_id"])
    motor = crear_motor_prueba()
    observaciones = defaultdict(list)
    for frame in frames:
        timestamp_ns = int(frame["timestamp_ns"])
        detecciones = tuple(
            _detection_from_record(registro)
            for registro in (frame.get("detections") or [])
        )
        actualizacion = motor.update(
            detecciones, event_ns=timestamp_ns, session_id=event_id
        )
        for track in actualizacion.tracks:
            observaciones[track.track_id].append(
                ObservacionPose(
                    event_ns=timestamp_ns,
                    detection=track.detection,
                    continuo=track.continuous,
                    hits=track.hits,
                )
            )
    return observaciones


def extraer_dataset(
    cache_root=CACHE_ROOT,
    cache_id=CACHE_ID,
    split=SPLIT,
    *,
    limite=None,
    seleccion=None,
    paso_s=PASO_S_DEFECTO,
    duraciones_s=DURACIONES_S,
    min_obs=MIN_OBS,
    progreso=True,
):
    """Extrae ventanas + características de la caché (solo train, mixed fuera).

    ``seleccion`` es una lista opcional de rutas (benchmark); ``limite``
    recorta las primeras N. Devuelve X, nombres, metadatos por fila, eventos
    binarios y estadísticas.
    """
    ajustes = load_shadow_rule_settings(VISOR_CONFIG_PATH)
    archivos = sorted((cache_root / cache_id / split).rglob("*.jsonl"))
    if seleccion is not None:
        archivos = list(seleccion)
    if limite is not None:
        archivos = archivos[:limite]

    nombres = None
    matrices = []
    filas = {"event_id": [], "duracion_s": [], "track_id": [], "fin_ns": []}
    eventos = {}
    ids_cache = []
    n_mixed = 0
    n_sin_ventanas = 0
    inicio = time.perf_counter()
    for posicion, ruta in enumerate(archivos):
        header, frames = _read_event_cache(ruta, cache_id=cache_id, split=split)
        event_id = str(header["event_id"])
        ids_cache.append(event_id)
        etiqueta = str(header.get("label") or "")
        if etiqueta not in ("fall", "not_fallen"):
            n_mixed += 1
            continue
        evento = {
            "event_id": event_id,
            "label": etiqueta,
            "subject": str(header.get("subject") or ""),
            "group": str(header.get("group") or ""),
            "dataset": str(header.get("dataset") or "unknown"),
        }
        eventos[event_id] = evento
        observaciones = _observaciones_por_track(header, frames)
        ventanas = generar_ventanas(
            observaciones,
            evento=evento,
            duraciones_s=duraciones_s,
            paso_s=paso_s,
            min_obs=min_obs,
            excluir_mixed=True,
        )
        if not ventanas:
            n_sin_ventanas += 1
        ordenadas = {
            track_id: sorted(historial, key=lambda o: o.event_ns)
            for track_id, historial in observaciones.items()
        }
        for ventana in ventanas:
            subconjunto = [ordenadas[ventana.track_id][i] for i in ventana.indices]
            caracteristicas = extraer_caracteristicas_track(
                subconjunto, ajustes_postura=ajustes.posture
            )
            if nombres is None:
                nombres = list(caracteristicas)
            elif set(caracteristicas) != set(nombres):
                raise ValueError(
                    f"esquema de características inconsistente en {event_id}"
                )
            matrices.append(
                np.array([caracteristicas[n] for n in nombres], dtype=np.float64)
            )
            filas["event_id"].append(event_id)
            filas["duracion_s"].append(float(ventana.duracion_solicitada_s))
            filas["track_id"].append(int(ventana.track_id))
            filas["fin_ns"].append(int(ventana.fin_ns))
        if progreso and (posicion + 1) % 50 == 0:
            transcurrido = time.perf_counter() - inicio
            print(
                f"  extracción: {posicion + 1}/{len(archivos)} eventos "
                f"({len(matrices)} ventanas, {transcurrido:.1f} s)",
                flush=True,
            )

    X = np.vstack(matrices) if matrices else np.empty((0, len(nombres or [])))
    X[~np.isfinite(X)] = np.nan
    return {
        "X": X,
        "nombres": nombres or [],
        "metadatos": filas,
        "eventos": eventos,
        "ids_cache": ids_cache,
        "estadisticas": {
            "n_eventos_leidos": len(archivos),
            "n_eventos_binarios": len(eventos),
            "n_eventos_mixed_excluidos": n_mixed,
            "n_eventos_sin_ventanas": n_sin_ventanas,
            "n_ventanas": int(X.shape[0]),
            "n_caracteristicas": int(X.shape[1]),
        },
        "tiempo_s": time.perf_counter() - inicio,
    }


# ---------------------------------------------------------------------------
# Referencias de reglas (S29) y C2
# ---------------------------------------------------------------------------

def cargar_predicciones_reglas(ruta, ids_cache, ids_binarios, etiquetas, exigir_conjunto_completo=True):
    """c8gap+trunk20 y C2 desde el payload S29, alineados por event_id.

    ``ids_cache`` son todos los eventos de la caché (incluye mixed) y
    ``etiquetas`` el mapa event_id -> etiqueta binaria. Con
    ``exigir_conjunto_completo`` se exige igualdad exacta de conjuntos; con
    False (corridas parciales) basta con que la caché sea subconjunto.
    Recalcula las métricas de ambos vectores y las contrasta con el payload
    para detectar cualquier desalineación.
    """
    payload = json.loads(Path(ruta).read_text(encoding="utf-8"))
    ids_ref = list(payload["metadata"]["event_ids"])
    if exigir_conjunto_completo:
        if set(ids_ref) != set(ids_cache):
            raise ValueError(
                "el conjunto de eventos de la referencia no coincide con la caché"
            )
    elif not set(ids_cache) <= set(ids_ref):
        raise ValueError(
            "la referencia no contiene todos los eventos leídos de la caché"
        )
    por_etiqueta = {fila["etiqueta"]: fila for fila in payload["resultados"]}
    y_vec = [1 if etiquetas[e] == "fall" else 0 for e in ids_binarios]
    metricas = {}
    vectores = {}
    for nombre, clave in (("reglas_c8gap_trunk20", "trunk20"), ("c2", "ancla_c2")):
        vector = alinear_por_evento(
            ids_ref, por_etiqueta[clave]["predicciones_evento"], ids_binarios
        )
        propias = metricas_evento(y_vec, [int(v) for v in vector])
        esperadas = por_etiqueta[clave]["metricas"]
        if exigir_conjunto_completo:
            for campo in ("tp", "fp", "fn", "tn"):
                if propias[campo] != esperadas[campo]:
                    raise ValueError(
                        f"desalineación de {nombre}: {campo} recalculado "
                        f"{propias[campo]} != payload {esperadas[campo]}"
                    )
        metricas[nombre] = propias
        vectores[nombre] = {e: bool(v) for e, v in zip(ids_binarios, vector)}
    return {
        "reglas_c8gap_trunk20": vectores["reglas_c8gap_trunk20"],
        "c2": vectores["c2"],
        "metricas_recalculadas": metricas,
    }


# ---------------------------------------------------------------------------
# Evaluación anidada
# ---------------------------------------------------------------------------

def _puntuar(modelo, X):
    return np.asarray(modelo.predict_proba(X)[:, 1], dtype=np.float64)


def evaluar_anidado(
    dataset,
    *,
    modelos=MODELOS,
    n_splits_externo=N_SPLITS_EXTERNO,
    n_splits_interno=N_SPLITS_INTERNO,
    tiempo_max_s=TIEMPO_MAX_ENTRENAMIENTO_S,
    progreso=True,
):
    """Outer GroupKFold(5) por G1 + umbral interno por fold y conjunto de duración."""
    from sklearn.model_selection import GroupKFold

    X = dataset["X"]
    eventos = dataset["eventos"]
    metadatos = dataset["metadatos"]
    ids_eventos = sorted(eventos)
    y_evento = {e: 1 if eventos[e]["label"] == "fall" else 0 for e in ids_eventos}
    grupos_g1 = {e: eventos[e]["group"] for e in ids_eventos}
    claves_g2 = {
        e: clave_g2(e, eventos[e]["dataset"], eventos[e]["group"])
        for e in ids_eventos
    }
    folds = asignar_folds_externos(
        [
            {"event_id": e, "group": grupos_g1[e], "label": eventos[e]["label"]}
            for e in ids_eventos
        ],
        n_splits=n_splits_externo,
    )
    verificacion = verificar_folds_sin_fugas(folds, grupos_g1, claves_g2)

    filas_por_evento = defaultdict(list)
    for indice, event_id in enumerate(metadatos["event_id"]):
        filas_por_evento[event_id].append(indice)
    duraciones_fila = metadatos["duracion_s"]
    event_ids_fila = metadatos["event_id"]

    inicio = time.perf_counter()
    resultados = {}
    latencias_ms = {}
    tiempos_modelo = {}
    parcial = False

    for nombre_modelo in modelos:
        if parcial:
            break
        inicio_modelo = time.perf_counter()
        scores_ventanas_oof = defaultdict(list)
        registro = {
            conjunto: {
                "umbral_por_evento": {},
                "umbrales_por_fold": [],
                "scores_inner_por_fold": [],
                "fallbacks_clase_unica": 0,
                "fallbacks_inner_sin_clase": 0,
            }
            for conjunto in CONJUNTOS_DURACION
        }
        for fold in folds:
            if time.perf_counter() - inicio > tiempo_max_s:
                parcial = True
                print(
                    f"  techo de reloj alcanzado en {nombre_modelo}; "
                    "se documenta como parcial",
                    flush=True,
                )
                break
            train_ids = fold["train"]
            test_ids = fold["test"]
            filas_train = [i for e in train_ids for i in filas_por_evento[e]]
            filas_test = [i for e in test_ids for i in filas_por_evento[e]]
            if not filas_train or not filas_test:
                raise RuntimeError(f"fold {fold['fold']} sin filas de ventanas")

            # --- CV interna: umbral solo con el train del fold externo ---
            ids_inner = sorted(train_ids)
            grupos_inner = [grupos_g1[e] for e in ids_inner]
            y_inner_evento = [y_evento[e] for e in ids_inner]
            divisor = GroupKFold(n_splits=n_splits_interno)
            pool = {"event_id": [], "duracion_s": [], "score": []}
            for idx_in, idx_val in divisor.split(
                np.zeros(len(ids_inner)), y_inner_evento, grupos_inner
            ):
                filas_in = [i for j in idx_in for i in filas_por_evento[ids_inner[j]]]
                filas_val = [i for j in idx_val for i in filas_por_evento[ids_inner[j]]]
                y_in = [y_evento[event_ids_fila[i]] for i in filas_in]
                if len(set(y_in)) < 2:
                    for conjunto in CONJUNTOS_DURACION:
                        registro[conjunto]["fallbacks_inner_sin_clase"] += 1
                    continue
                modelo = crear_modelo(
                    nombre_modelo, semilla=SEMILLA_MODELOS, n_jobs=1
                )
                modelo.fit(X[filas_in], y_in)
                scores_val = _puntuar(modelo, X[filas_val])
                pool["event_id"].extend(event_ids_fila[i] for i in filas_val)
                pool["duracion_s"].extend(duraciones_fila[i] for i in filas_val)
                pool["score"].extend(float(s) for s in scores_val)

            umbrales_fold = {}
            for conjunto, filtro in CONJUNTOS_DURACION.items():
                scores_inner = puntuar_eventos(
                    pool["event_id"],
                    pool["score"],
                    ids_inner,
                    pool["duracion_s"],
                    filtro_duracion=filtro,
                )
                y_vec = [y_evento[e] for e in ids_inner]
                if len(set(y_vec)) < 2 or not pool["score"]:
                    umbral = 0.5
                    registro[conjunto]["fallbacks_clase_unica"] += 1
                else:
                    umbral = seleccionar_umbral(
                        [scores_inner[e] for e in ids_inner], y_vec
                    )["umbral"]
                umbrales_fold[conjunto] = umbral
                registro[conjunto]["umbrales_por_fold"].append(
                    {"fold": fold["fold"], "umbral": umbral}
                )
                registro[conjunto]["scores_inner_por_fold"].append(
                    {"fold": fold["fold"], "scores": scores_inner}
                )

            # --- Refit con el train completo del fold externo ---
            y_train = [y_evento[event_ids_fila[i]] for i in filas_train]
            if len(set(y_train)) < 2:
                scores_test = np.zeros(len(filas_test))
                for conjunto in CONJUNTOS_DURACION:
                    registro[conjunto]["fallbacks_clase_unica"] += 1
            else:
                modelo_final = crear_modelo(
                    nombre_modelo, semilla=SEMILLA_MODELOS, n_jobs=1
                )
                modelo_final.fit(X[filas_train], y_train)
                if fold["fold"] == 0:
                    muestra = filas_test[: min(200, len(filas_test))]
                    t0 = time.perf_counter()
                    _puntuar(modelo_final, X[muestra])
                    latencias_ms[nombre_modelo] = (
                        (time.perf_counter() - t0) / len(muestra) * 1000.0
                    )
                scores_test = _puntuar(modelo_final, X[filas_test])
            for posicion, indice in enumerate(filas_test):
                scores_ventanas_oof[event_ids_fila[indice]].append(
                    (duraciones_fila[indice], float(scores_test[posicion]))
                )
            for conjunto in CONJUNTOS_DURACION:
                for event_id in test_ids:
                    registro[conjunto]["umbral_por_evento"][event_id] = umbrales_fold[
                        conjunto
                    ]
            if progreso:
                print(
                    f"  {nombre_modelo}: fold {fold['fold'] + 1}/{len(folds)} "
                    f"({time.perf_counter() - inicio_modelo:.1f} s)",
                    flush=True,
                )

        # --- Scores de evento OOF por conjunto de duración ---
        resultados[nombre_modelo] = {}
        for conjunto, filtro in CONJUNTOS_DURACION.items():
            scores_evento = {}
            for event_id in ids_eventos:
                valores = [
                    score
                    for duracion, score in scores_ventanas_oof.get(event_id, [])
                    if filtro is None or duracion in filtro
                ]
                scores_evento[event_id] = max(valores) if valores else 0.0
            umbrales = registro[conjunto]["umbral_por_evento"]
            pred = {
                e: bool(scores_evento[e] >= umbrales[e]) if e in umbrales else False
                for e in ids_eventos
            }
            resultados[nombre_modelo][conjunto] = {
                "scores_oof": scores_evento,
                "pred_ml_oof": pred,
                "umbral_por_evento": umbrales,
                "umbrales_por_fold": registro[conjunto]["umbrales_por_fold"],
                "scores_inner_por_fold": registro[conjunto]["scores_inner_por_fold"],
                "fallbacks_clase_unica": registro[conjunto]["fallbacks_clase_unica"],
                "fallbacks_inner_sin_clase": registro[conjunto][
                    "fallbacks_inner_sin_clase"
                ],
            }
        tiempos_modelo[nombre_modelo] = time.perf_counter() - inicio_modelo

    return {
        "resultados": resultados,
        "folds": folds,
        "verificacion_folds": verificacion,
        "latencias_ms_ventana": latencias_ms,
        "tiempos_modelo_s": tiempos_modelo,
        "tiempo_s": time.perf_counter() - inicio,
        "parcial": parcial,
        "ids_eventos": ids_eventos,
        "y_evento": y_evento,
        "grupos_g1": grupos_g1,
        "claves_g2": claves_g2,
    }


# ---------------------------------------------------------------------------
# Métricas, puertas y payload
# ---------------------------------------------------------------------------

def _metricas_por_modo(evaluacion, referencias):
    ids = evaluacion["ids_eventos"]
    y = evaluacion["y_evento"]
    reglas = referencias["reglas_c8gap_trunk20"]
    c2 = referencias["c2"]
    grupos_g1 = evaluacion["grupos_g1"]
    claves_g2 = evaluacion["claves_g2"]
    y_vec = [bool(y[e]) for e in ids]
    base_vec = [c2[e] for e in ids]
    grupos_g1_vec = [grupos_g1[e] for e in ids]
    grupos_g2_vec = [claves_g2[e] for e in ids]

    salida = {}
    for nombre_modelo, por_conjunto in evaluacion["resultados"].items():
        salida[nombre_modelo] = {}
        for conjunto, datos in por_conjunto.items():
            modos = {}
            for modo in MODOS:
                pred = {
                    e: combinar_modo(reglas[e], datos["pred_ml_oof"][e], modo)
                    for e in ids
                }
                pred_vec = [pred[e] for e in ids]
                metricas = metricas_evento(
                    [y[e] for e in ids], [int(v) for v in pred_vec]
                )
                puerta_g1 = evaluar_puerta(
                    "G1_grupo_cabecera", y_vec, pred_vec, base_vec, grupos_g1_vec
                )
                puerta_g2 = evaluar_puerta(
                    "G2_actor_estricto", y_vec, pred_vec, base_vec, grupos_g2_vec
                )
                modos[modo] = {
                    "metricas": metricas,
                    "pred_oof": pred,
                    "gate": {
                        "g1": puerta_g1,
                        "g2": puerta_g2,
                        "pasa_ambos": bool(puerta_g1["pasa"] and puerta_g2["pasa"]),
                    },
                }
            salida[nombre_modelo][conjunto] = {
                "scores_oof": datos["scores_oof"],
                "umbral_por_evento": datos["umbral_por_evento"],
                "umbrales_por_fold": datos["umbrales_por_fold"],
                "scores_inner_por_fold": datos["scores_inner_por_fold"],
                "fallbacks_clase_unica": datos["fallbacks_clase_unica"],
                "fallbacks_inner_sin_clase": datos["fallbacks_inner_sin_clase"],
                "modos": modos,
            }
    return salida


def _por_dataset(evaluacion, eventos):
    ids = evaluacion["ids_eventos"]
    y = evaluacion["y_evento"]
    salida = {}
    for nombre_modelo, por_conjunto in evaluacion["resultados"].items():
        for conjunto, datos in por_conjunto.items():
            for dataset in sorted({eventos[e]["dataset"] for e in ids}):
                sub = [e for e in ids if eventos[e]["dataset"] == dataset]
                pred = [datos["pred_ml_oof"][e] for e in sub]
                salida.setdefault(dataset, {}).setdefault(nombre_modelo, {})[
                    conjunto
                ] = metricas_evento([y[e] for e in sub], [int(v) for v in pred])
    return salida


def _resumen_csv(salida):
    filas = []
    for modelo, por_conjunto in salida.items():
        for conjunto, datos_conjunto in por_conjunto.items():
            for modo, datos in datos_conjunto["modos"].items():
                m = datos["metricas"]
                g1 = datos["gate"]["g1"]
                g2 = datos["gate"]["g2"]
                filas.append(
                    {
                        "modelo": modelo,
                        "conjunto_duracion": conjunto,
                        "modo": modo,
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "tn": m["tn"],
                        "precision": round(m["precision"], 6),
                        "recall": round(m["recall"], 6),
                        "especificidad": round(m["especificidad"], 6),
                        "f1": round(m["f1"], 6),
                        "f2": round(m["f2"], 6),
                        "f3": round(m["f3"], 6),
                        "gate_g1_pasa": g1["pasa"],
                        "gate_g2_pasa": g2["pasa"],
                        "gate_g1_fp": g1["criterios"]["fp_pooled_le_60"]["valor"],
                        "gate_g1_neto": g1["discordantes_vs_c2"]["net_tp_gain"],
                        "gate_g1_ci_lo": g1["criterios"]["ci95_recall_delta_lo_gt_0"][
                            "valor_limite_inferior"
                        ],
                        "gate_g2_fp": g2["criterios"]["fp_pooled_le_60"]["valor"],
                        "gate_g2_neto": g2["discordantes_vs_c2"]["net_tp_gain"],
                        "gate_g2_ci_lo": g2["criterios"]["ci95_recall_delta_lo_gt_0"][
                            "valor_limite_inferior"
                        ],
                    }
                )
    return filas


def _escribir_csv(filas, ruta):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8", newline="") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)


def _version(paquete):
    try:
        modulo = __import__(paquete)
        return getattr(modulo, "__version__", "desconocida")
    except Exception:  # pragma: no cover - informativo
        return "no disponible"


def _fold_por_evento(folds):
    return {event_id: fold["fold"] for fold in folds for event_id in fold["test"]}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _rutas_benchmark(archivos, n):
    if n <= 0:
        return []
    if n >= len(archivos):
        return list(archivos)
    salto = len(archivos) / n
    return [archivos[int(i * salto)] for i in range(n)]


def ejecutar_benchmark(args):
    archivos = sorted((CACHE_ROOT / CACHE_ID / SPLIT).rglob("*.jsonl"))
    seleccion = _rutas_benchmark(archivos, args.benchmark)
    print(f"benchmark: {len(seleccion)} eventos de {len(archivos)}", flush=True)
    inicio = time.perf_counter()
    dataset = extraer_dataset(
        seleccion=seleccion, paso_s=args.paso_s, progreso=False
    )
    tiempo_extraccion = time.perf_counter() - inicio
    factor = len(archivos) / max(1, len(seleccion))
    proyeccion_extraccion = tiempo_extraccion * factor

    tiempos_fit = {}
    for nombre_modelo in MODELOS:
        y = [1 if dataset["eventos"][e]["label"] == "fall" else 0 for e in dataset["metadatos"]["event_id"]]
        if len(set(y)) < 2:
            tiempos_fit[nombre_modelo] = None
            continue
        modelo = crear_modelo(nombre_modelo, semilla=SEMILLA_MODELOS, n_jobs=1)
        t0 = time.perf_counter()
        modelo.fit(dataset["X"], y)
        modelo.predict_proba(dataset["X"][:50])
        tiempos_fit[nombre_modelo] = time.perf_counter() - t0

    validos = [t for t in tiempos_fit.values() if t is not None]
    media_fit = sum(validos) / len(validos) if validos else None
    n_fits_completos = len(MODELOS) * N_SPLITS_EXTERNO * (N_SPLITS_INTERNO + 1)
    proyeccion_entrenamiento = (
        media_fit * n_fits_completos * factor if media_fit is not None else None
    )
    proyeccion_total = proyeccion_extraccion + (proyeccion_entrenamiento or 0.0)
    informe = {
        "n_eventos_benchmark": len(seleccion),
        "n_eventos_cache": len(archivos),
        "n_ventanas_benchmark": dataset["estadisticas"]["n_ventanas"],
        "paso_s": args.paso_s,
        "tiempo_extraccion_s": tiempo_extraccion,
        "factor_extrapolacion": factor,
        "proyeccion_extraccion_s": proyeccion_extraccion,
        "tiempos_fit_s": tiempos_fit,
        "media_fit_s": media_fit,
        "n_fits_completos": n_fits_completos,
        "proyeccion_entrenamiento_s": proyeccion_entrenamiento,
        "proyeccion_total_s": proyeccion_total,
        "techo_reloj_s": TIEMPO_MAX_ENTRENAMIENTO_S,
        "cabe_en_techo": proyeccion_total <= TIEMPO_MAX_ENTRENAMIENTO_S,
        "nota": (
            "Proyección grosera: extracción lineal en eventos y entrenamiento "
            "lineal en filas y en número de ajustes; mide el orden de magnitud, "
            "no el tiempo exacto."
        ),
    }
    print(json.dumps(informe, ensure_ascii=False, indent=2), flush=True)
    if args.salida_benchmark:
        args.salida_benchmark.parent.mkdir(parents=True, exist_ok=True)
        args.salida_benchmark.write_text(
            json.dumps(informe, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"benchmark guardado en {args.salida_benchmark}", flush=True)
    return 0


def ejecutar_completo(args):
    inicio_total = time.perf_counter()
    print("extrayendo ventanas y características (solo train, mixed fuera)...", flush=True)
    dataset = extraer_dataset(limite=args.limite, paso_s=args.paso_s)
    print(
        f"extracción: {dataset['estadisticas']} en {dataset['tiempo_s']:.1f} s",
        flush=True,
    )
    ids_eventos = sorted(dataset["eventos"])
    etiquetas = {e: dataset["eventos"][e]["label"] for e in ids_eventos}
    referencias = cargar_predicciones_reglas(
        REGLAS_S29,
        dataset["ids_cache"],
        ids_eventos,
        etiquetas,
        exigir_conjunto_completo=args.limite is None,
    )
    print(
        "referencias recalculadas: "
        + json.dumps(referencias["metricas_recalculadas"], ensure_ascii=False),
        flush=True,
    )
    print("entrenando (anidado, n_jobs=1)...", flush=True)
    evaluacion = evaluar_anidado(dataset)
    print(
        f"entrenamiento: {evaluacion['tiempo_s']:.1f} s "
        f"(parcial={evaluacion['parcial']})",
        flush=True,
    )
    salida = _metricas_por_modo(evaluacion, referencias)
    por_dataset = _por_dataset(evaluacion, dataset["eventos"])
    filas_csv = _resumen_csv(salida)

    benchmark = None
    if args.benchmark_json and args.benchmark_json.exists():
        benchmark = json.loads(args.benchmark_json.read_text(encoding="utf-8"))

    desviaciones = []
    if args.paso_s != PASO_S_DEFECTO:
        desviaciones.append(
            f"paso_s={args.paso_s} (por defecto {PASO_S_DEFECTO}); solo el paso "
            "cambió, el protocolo de fugas se mantiene"
        )

    payload = {
        "schema_version": 1,
        "metadata": {
            "descripcion": (
                "S32/F0-F1: evaluación anidada agrupada de ML clásico "
                "(logística/RF/XGBoost) sobre ventanas causales 2/4/8 s con "
                "etiqueta débil de evento (MIL) y score de evento = máximo de "
                "ventana. Outer GroupKFold(5) por G1, umbral interno "
                "GroupKFold(3) maximizando F2, modos independiente/cascada/"
                "complemento contra c8gap+trunk20 (S29) y puerta G1/G2 vs C2. "
                "Sin fugas: el escalado, la imputación y el umbral viven dentro "
                "de los folds. Sin cambios en src/."
            ),
            "cache_id": CACHE_ID,
            "split": SPLIT,
            "paso_s": args.paso_s,
            "duraciones_s": list(DURACIONES_S),
            "min_obs": MIN_OBS,
            "excluir_mixed": True,
            "conjuntos_duracion": {
                clave: (list(valor) if valor else "todas")
                for clave, valor in CONJUNTOS_DURACION.items()
            },
            "modos": list(MODOS),
            "modelos": list(MODELOS),
            "semillas": {"modelos": SEMILLA_MODELOS, "bootstrap": SEMILLA},
            "n_splits_externo": N_SPLITS_EXTERNO,
            "n_splits_interno": N_SPLITS_INTERNO,
            "n_resamples_puerta": N_RESAMPLES_PUERTA,
            "presupuesto_gate": {
                "fp_pooled_max": FP_PRESUPUESTO,
                "net_tp_gain_min": NET_TP_MINIMO,
                "ci95_recall_delta_lo": "> 0",
            },
            "referencia_reglas": "c8gap+trunk20 (S29)",
            "baseline_puerta": "C2 (ancla S29)",
            "estadisticas_extraccion": dataset["estadisticas"],
            "n_ids_cache": len(dataset["ids_cache"]),
            "n_eventos_puntuados": len(ids_eventos),
            "nombres_caracteristicas": dataset["nombres"],
            "verificacion_folds": evaluacion["verificacion_folds"],
            "folds": [
                {"fold": f["fold"], "test": f["test"]} for f in evaluacion["folds"]
            ],
            "eventos": {
                e: {
                    "label": dataset["eventos"][e]["label"],
                    "dataset": dataset["eventos"][e]["dataset"],
                    "group": evaluacion["grupos_g1"][e],
                    "g2": evaluacion["claves_g2"][e],
                    "fold": _fold_por_evento(evaluacion["folds"])[e],
                }
                for e in ids_eventos
            },
            "inner_umbrales_por_fold": {
                modelo: {
                    conjunto: datos["umbrales_por_fold"]
                    for conjunto, datos in por_conjunto.items()
                }
                for modelo, por_conjunto in evaluacion["resultados"].items()
            },
            "fallbacks": {
                modelo: {
                    conjunto: {
                        "clase_unica": datos["fallbacks_clase_unica"],
                        "inner_sin_clase": datos["fallbacks_inner_sin_clase"],
                    }
                    for conjunto, datos in por_conjunto.items()
                }
                for modelo, por_conjunto in evaluacion["resultados"].items()
            },
            "latencias_ms_por_ventana": evaluacion["latencias_ms_ventana"],
            "tiempos_s": {
                "extraccion": dataset["tiempo_s"],
                "entrenamiento": evaluacion["tiempo_s"],
                "por_modelo": evaluacion["tiempos_modelo_s"],
                "total": time.perf_counter() - inicio_total,
            },
            "benchmark": benchmark,
            "desviaciones": desviaciones,
            "limitaciones": [
                "Supervisión débil: una ventana de un evento fall no es una caída; solo la etiqueta de evento es supervisión.",
                "El split externo se define por G1 (cabecera); los solapes de G2 (actor estricto) se reportan como limitación.",
                "C2 del payload S29 tiene FP distinto al replay del README temporal_classifier (47 vs 60); la puerta conserva el criterio predeclarado FP<=60.",
                "La validación agrupada sobre train no es validación independiente del modelo YOLO.",
                "Los eventos sin ventanas puntúan 0,0 (sin evidencia => sin aviso) y se documentan.",
            ],
            "versiones": {
                "sklearn": _version("sklearn"),
                "xgboost": _version("xgboost"),
                "numpy": _version("numpy"),
            },
        },
        "referencias": {
            "metricas_recalculadas": referencias["metricas_recalculadas"],
            "predicciones": {
                "reglas_c8gap_trunk20": referencias["reglas_c8gap_trunk20"],
                "c2": referencias["c2"],
            },
        },
        "resultados": salida,
        "por_dataset_independiente": por_dataset,
    }
    args.salida_json.parent.mkdir(parents=True, exist_ok=True)
    args.salida_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _escribir_csv(filas_csv, args.salida_csv)
    print(f"payload: {args.salida_json}", flush=True)
    print(f"csv: {args.salida_csv}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "S32 F0/F1: benchmark o evaluación anidada agrupada de ML clásico "
            "sobre ventanas causales de la caché train (solo lectura)."
        )
    )
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--benchmark", type=int, metavar="N", help="mide N eventos y extrapola")
    grupo.add_argument("--ejecutar", action="store_true", help="corrida completa")
    parser.add_argument("--paso-s", type=float, default=PASO_S_DEFECTO)
    parser.add_argument("--limite", type=int, default=None, help="solo pruebas parciales")
    parser.add_argument("--salida-json", type=Path, default=SALIDA_JSON)
    parser.add_argument("--salida-csv", type=Path, default=SALIDA_CSV)
    parser.add_argument("--salida-benchmark", type=Path, default=None)
    parser.add_argument("--benchmark-json", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.benchmark is not None and args.benchmark < 1:
        parser.error("--benchmark debe ser un entero positivo")
    if args.benchmark is not None:
        return ejecutar_benchmark(args)
    return ejecutar_completo(args)


if __name__ == "__main__":
    raise SystemExit(main())
