"""O5 (S25/T42): nested grouped validation over recorded per-event predictions.

Tabular analysis only: this module never replays the motor, never runs
inference and never touches the prediction cache beyond reading each
cache file's first-line header (which carries the event ``group``).

Protocol (predeclared in S25, acceptance gate fixed before the O4 sweep):

1. Collapse effective duplicates first: configs sharing the identical
   prediction vector keep one representative (earliest stage A > B > C,
   then smallest config_id). All selection operates on representatives.
2. Groupings: G1 = cache header ``group``. G2 (actor-strict sensitivity)
   merges FallVision header groups sharing the actor token embedded in
   the event_id (e.g. ``__B_N_`` recurs in ``f_raw_b_2`` and
   ``nf_raw_b_1``); non-FallVision events keep (dataset, group).
3. Outer folds: StratifiedGroupKFold (5 splits, shuffle, seed 20261211)
   over SCORED events only (fall/not_fallen; mixed excluded from metrics
   and from the splitter input, so groups containing only mixed events
   never enter a fold).
4. Inner selection per outer fold uses only that fold's train events,
   under a rate-matched FP budget round(60 * n_notfallen_inner / 259).
5. Pooled out-of-fold predictions are compared against the frozen
   baseline on the same scored events. Detector gate (predeclared):
   pooled FP <= 60 AND net discordant TP gain >= 8 AND lower bound of
   the 95% group-bootstrap CI for the recall delta > 0. The permanence
   guard of the S25 gate belongs to O6 and is NOT evaluated here.
6. Group bootstrap: 2000 resamples of groups (seed 20261211), percentile
   95% CI for the recall delta and the FP delta.
7. In-sample best-config contrast (optimistic, not acceptance evidence).
8. Per-dataset pooled-OOF metrics.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PREDICCIONES_PATH = (
    REPO_ROOT / "experiments" / "s25_motor" / "salidas" / "predicciones_por_config_s24.json"
)
CALIBRACION_PATH = (
    REPO_ROOT / "experiments" / "permanencia" / "salidas" / "calibracion_definitiva_s24.json"
)
SALIDA_PATH = (
    REPO_ROOT / "experiments" / "s25_motor" / "salidas" / "o5_validacion_agrupada_s24.json"
)

SEMILLA = 20261211
N_SPLITS = 5
N_RESAMPLES_BOOTSTRAP = 2000
FP_PRESUPUESTO_TOTAL = 60
BASELINE_CONFIG_ID = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"
VARIANTE_CALIBRACION = "bilateral_sombra_35_0.4"


# ---------------------------------------------------------------------------
# Pure helpers (covered by tests/test_validacion_o5.py with synthetic arrays)
# ---------------------------------------------------------------------------

def rango_etapa(stage):
    """Rank a sweep stage string: A (sensibilidad) < B (interacciones) < C."""
    m = re.search(r"stage_([ABC])", stage or "")
    if not m:
        return 99
    return {"A": 0, "B": 1, "C": 2}[m.group(1)]


def colapsar_duplicados(predicciones, fuente_por_config):
    """Group configs by identical prediction vector and keep one representative.

    The representative of each distinct vector is the member with the
    earliest stage (A > B > C), breaking ties by smallest config_id.
    """
    por_vector = {}
    for config_id, vector in predicciones.items():
        por_vector.setdefault(tuple(vector), []).append(config_id)

    def clave_orden(config_id):
        return (rango_etapa(fuente_por_config[config_id]["stage"]), config_id)

    grupos = []
    mapa = {}
    for miembros in por_vector.values():
        ordenados = sorted(miembros, key=clave_orden)
        representante = ordenados[0]
        for config_id in ordenados:
            mapa[config_id] = representante
        grupos.append(
            {
                "representante": representante,
                "miembros": ordenados,
                "stage": fuente_por_config[representante]["stage"],
                "overlay": fuente_por_config[representante]["overlay"],
            }
        )
    grupos.sort(
        key=lambda g: (rango_etapa(g["stage"]), g["representante"])
    )
    return {
        "representantes": [g["representante"] for g in grupos],
        "grupos": grupos,
        "mapa": mapa,
        "n_grupos_colapsados": sum(1 for g in grupos if len(g["miembros"]) > 1),
        "n_grupos_singleton": sum(1 for g in grupos if len(g["miembros"]) == 1),
    }


def _division_segura(numerador, denominador):
    return numerador / denominador if denominador else 0.0


def _f_beta(precision, recall, beta):
    denominador = beta * beta * precision + recall
    if denominador == 0:
        return 0.0
    return (1 + beta * beta) * precision * recall / denominador


def calcular_metricas(y_true, y_pred):
    """Confusion counts and derived metrics for boolean label/prediction lists."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred deben tener la misma longitud")
    tp = sum(1 for y, p in zip(y_true, y_pred) if y and p)
    fp = sum(1 for y, p in zip(y_true, y_pred) if not y and p)
    fn = sum(1 for y, p in zip(y_true, y_pred) if y and not p)
    tn = sum(1 for y, p in zip(y_true, y_pred) if not y and not p)
    precision = _division_segura(tp, tp + fp)
    recall = _division_segura(tp, tp + fn)
    specificity = _division_segura(tn, tn + fp)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": _f_beta(precision, recall, 1.0),
        "f2": _f_beta(precision, recall, 2.0),
        "f3": _f_beta(precision, recall, 3.0),
    }


def presupuesto_fp(n_notfallen_inner, total_notfallen=259, presupuesto_total=60):
    """Rate-matched FP budget for an inner (train) subset."""
    return round(presupuesto_total * n_notfallen_inner / total_notfallen)


def seleccionar_configuracion_interna(
    y_true, predicciones, indices, candidatos, total_notfallen=259, presupuesto_total=60
):
    """Pick the best eligible config using only ``indices`` events.

    Eligible iff fp on the inner events <= rate-matched budget. Ranking:
    max recall, then higher precision, then lower fp, then smallest
    config_id. Raises ValueError when no candidate is eligible.
    Returns (config_id, metrics_on_inner, budget).
    """
    y_inner = [y_true[i] for i in indices]
    n_notfallen_inner = sum(1 for y in y_inner if y is False)
    presupuesto = presupuesto_fp(n_notfallen_inner, total_notfallen, presupuesto_total)

    elegibles = []
    for config_id in candidatos:
        vector = predicciones[config_id]
        metricas = calcular_metricas(y_inner, [vector[i] for i in indices])
        if metricas["fp"] <= presupuesto:
            elegibles.append((config_id, metricas))
    if not elegibles:
        raise ValueError(
            f"ningun candidato cumple el presupuesto FP inner (<= {presupuesto})"
        )

    elegibles.sort(
        key=lambda par: (
            -par[1]["recall"],
            -par[1]["precision"],
            par[1]["fp"],
            par[0],
        )
    )
    config_id, metricas = elegibles[0]
    return config_id, metricas, presupuesto


def problemas_de_fold(grupos, y_true, idx_train, idx_test):
    """Report (as strings) group overlap between parts and missing classes."""
    problemas = []
    grupos_train = {grupos[i] for i in idx_train}
    grupos_test = {grupos[i] for i in idx_test}
    solape = sorted(grupos_train & grupos_test)
    if solape:
        problemas.append(f"solape de grupos train/test: {solape}")
    for nombre, indices in (("train", idx_train), ("test", idx_test)):
        clases = {y_true[i] for i in indices}
        if True not in clases:
            problemas.append(f"clase fall ausente en {nombre}")
        if False not in clases:
            problemas.append(f"clase not_fallen ausente en {nombre}")
    return problemas


def comprobar_fold(grupos, y_true, idx_train, idx_test):
    """Raise AssertionError if the fold has overlap or a missing class."""
    problemas = problemas_de_fold(grupos, y_true, idx_train, idx_test)
    if problemas:
        raise AssertionError("; ".join(problemas))
    return {
        "solape_grupos": 0,
        "n_train": len(idx_train),
        "n_test": len(idx_test),
    }


def ensamblar_oof(n_eventos, folds_test, seleccionados, predicciones):
    """Assemble pooled OOF predictions; each event may be assigned only once."""
    if len(folds_test) != len(seleccionados):
        raise ValueError("folds_test y seleccionados deben estar alineados")
    oof = [None] * n_eventos
    for indices_test, config_id in zip(folds_test, seleccionados):
        vector = predicciones[config_id]
        for i in indices_test:
            if oof[i] is not None:
                raise AssertionError(f"evento {i} asignado dos veces en el OOF")
            oof[i] = vector[i]
    return oof


def extraer_token_actor(event_id, dataset):
    """FallVision actor token embedded in the event_id (e.g. ``B_N``).

    FallVision ids look like ``fallvision__f_raw_b_2__B_N_177_resized``:
    the last ``__`` component starts with ``<LETTER>_<LETTER>_``. That
    token recurs across header groups (``f_raw_b_2`` and ``nf_raw_b_1``
    both carry ``B_N``), which is the leak the strict G2 grouping closes.
    Returns None for non-FallVision datasets.
    """
    if dataset != "fallvision":
        return None
    ultimo = event_id.rsplit("__", 1)[-1]
    m = re.match(r"([A-Z]+_[A-Z]+)(?:_|$)", ultimo)
    if not m:
        raise ValueError(f"sin token de actor en event_id FallVision: {event_id}")
    return m.group(1)


def clave_g2(event_id, dataset, grupo):
    """Strict actor-level cluster key: (dataset, actor token) for FallVision."""
    if dataset == "fallvision":
        return f"fallvision::{extraer_token_actor(event_id, dataset)}"
    return f"{dataset}::{grupo}"


def discordantes(y_true, pred_oof, pred_baseline, indices):
    """Discordant-pair counts between pooled OOF and baseline predictions."""
    idx_fall = [i for i in indices if y_true[i] is True]
    idx_no_fall = [i for i in indices if y_true[i] is False]
    ganancia_tp = sum(1 for i in idx_fall if pred_oof[i] and not pred_baseline[i])
    perdida_tp = sum(1 for i in idx_fall if not pred_oof[i] and pred_baseline[i])
    nuevos_fp = sum(1 for i in idx_no_fall if pred_oof[i] and not pred_baseline[i])
    fp_removidos = sum(1 for i in idx_no_fall if not pred_oof[i] and pred_baseline[i])
    return {
        "ganancia_tp_fall": ganancia_tp,
        "perdida_tp_fall": perdida_tp,
        "net_tp_gain": ganancia_tp - perdida_tp,
        "nuevos_fp": nuevos_fp,
        "fp_removidos": fp_removidos,
        "fp_delta": nuevos_fp - fp_removidos,
        "predicciones_solo_oof": sum(
            1 for i in indices if pred_oof[i] and not pred_baseline[i]
        ),
        "predicciones_solo_baseline": sum(
            1 for i in indices if not pred_oof[i] and pred_baseline[i]
        ),
    }


def _percentil(valores_ordenados, q):
    """Linear-interpolation percentile (same convention as numpy's default)."""
    n = len(valores_ordenados)
    if n == 0:
        return None
    posicion = q * (n - 1)
    bajo = int(posicion)
    alto = min(bajo + 1, n - 1)
    fraccion = posicion - bajo
    return valores_ordenados[bajo] + fraccion * (
        valores_ordenados[alto] - valores_ordenados[bajo]
    )


def bootstrap_por_grupos(
    grupos, y_true, pred_oof, pred_baseline, indices, n_resamples=2000, semilla=SEMILLA
):
    """Group bootstrap of the recall delta and FP delta (OOF vs baseline).

    Groups over ``indices`` are resampled with replacement; events are
    weighted by their group's multiplicity in each resample.
    """
    lista_grupos = sorted({grupos[i] for i in indices})
    agregado = {}
    for g in lista_grupos:
        idx = [i for i in indices if grupos[i] == g]
        agregado[g] = {
            "fall": sum(1 for i in idx if y_true[i] is True),
            "tp_oof": sum(1 for i in idx if y_true[i] and pred_oof[i]),
            "tp_base": sum(1 for i in idx if y_true[i] and pred_baseline[i]),
            "fp_oof": sum(1 for i in idx if not y_true[i] and pred_oof[i]),
            "fp_base": sum(1 for i in idx if not y_true[i] and pred_baseline[i]),
        }

    rng = random.Random(semilla)
    deltas_recall = []
    deltas_fp = []
    omitidas = 0
    for _ in range(n_resamples):
        multiplicidad = Counter(rng.choices(lista_grupos, k=len(lista_grupos)))
        fall_w = sum(multiplicidad[g] * agregado[g]["fall"] for g in multiplicidad)
        if fall_w == 0:
            omitidas += 1
            continue
        tp_oof_w = sum(multiplicidad[g] * agregado[g]["tp_oof"] for g in multiplicidad)
        tp_base_w = sum(multiplicidad[g] * agregado[g]["tp_base"] for g in multiplicidad)
        fp_oof_w = sum(multiplicidad[g] * agregado[g]["fp_oof"] for g in multiplicidad)
        fp_base_w = sum(multiplicidad[g] * agregado[g]["fp_base"] for g in multiplicidad)
        deltas_recall.append(tp_oof_w / fall_w - tp_base_w / fall_w)
        deltas_fp.append(fp_oof_w - fp_base_w)

    deltas_recall.sort()
    deltas_fp.sort()
    # Punctual (unweighted) deltas over all indices, for reference.
    fall_total = sum(agregado[g]["fall"] for g in lista_grupos)
    tp_oof_total = sum(agregado[g]["tp_oof"] for g in lista_grupos)
    tp_base_total = sum(agregado[g]["tp_base"] for g in lista_grupos)
    fp_oof_total = sum(agregado[g]["fp_oof"] for g in lista_grupos)
    fp_base_total = sum(agregado[g]["fp_base"] for g in lista_grupos)
    return {
        "n_resamples": n_resamples,
        "semilla": semilla,
        "n_grupos": len(lista_grupos),
        "n_resamples_validas": len(deltas_recall),
        "n_resamples_omitidas_sin_fall": omitidas,
        "metrica_recall": "delta de recall (OOF - baseline) por resample",
        "delta_recall_puntual": tp_oof_total / fall_total - tp_base_total / fall_total
        if fall_total
        else 0.0,
        "ci95_delta_recall": [
            _percentil(deltas_recall, 0.025),
            _percentil(deltas_recall, 0.975),
        ],
        "delta_fp_puntual": fp_oof_total - fp_base_total,
        "ci95_delta_fp": [
            _percentil(deltas_fp, 0.025),
            _percentil(deltas_fp, 0.975),
        ],
    }


# ---------------------------------------------------------------------------
# Fold generation and the full grouped-validation run for one grouping
# ---------------------------------------------------------------------------

def generar_folds(grupos_anotados, y_anotados, n_splits=N_SPLITS, semilla=SEMILLA):
    """StratifiedGroupKFold splits over scored events; returns (splits, version)."""
    import sklearn
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=semilla
    )
    x_dummy = [0] * len(y_anotados)
    splits = list(cv.split(x_dummy, y_anotados, grupos_anotados))
    return splits, sklearn.__version__


def ejecutar_validacion(
    nombre,
    grupos,
    y_true,
    indices_anotados,
    predicciones,
    representantes,
    fuente_por_config,
    pred_baseline,
    total_notfallen,
):
    """Run nested grouped validation for one grouping (G1 or G2).

    Returns (resultado, oof_completo_o_None). If any fold fails the
    overlap/class checks, resultado carries ``viable: False`` with the
    per-fold problems and no selection/OOF is attempted.
    """
    y_anotados = [y_true[i] for i in indices_anotados]
    grupos_anotados = [grupos[i] for i in indices_anotados]
    splits, version_sklearn = generar_folds(grupos_anotados, y_anotados)

    folds_global = []
    problemas_por_fold = []
    for k, (tr_pos, te_pos) in enumerate(splits):
        tr_global = [indices_anotados[p] for p in tr_pos]
        te_global = [indices_anotados[p] for p in te_pos]
        folds_global.append((tr_global, te_global))
        problemas_por_fold.append(
            {
                "fold": k,
                "problemas": problemas_de_fold(grupos, y_true, tr_global, te_global),
            }
        )

    resultado = {
        "agrupacion": nombre,
        "splitter": "StratifiedGroupKFold sobre eventos anotados (fall/not_fallen); "
        "los mixed quedan fuera del splitter y de las metricas",
        "sklearn_version": version_sklearn,
        "n_splits": N_SPLITS,
        "semilla": SEMILLA,
        "viable": all(not p["problemas"] for p in problemas_por_fold),
        "problemas_por_fold": problemas_por_fold,
    }
    if not resultado["viable"]:
        return resultado, None

    folds_test_global = []
    seleccionados = []
    folds_info = []
    for k, (tr_global, te_global) in enumerate(folds_global):
        comprobar_fold(grupos, y_true, tr_global, te_global)
        config_id, metricas_inner, presupuesto = seleccionar_configuracion_interna(
            y_true,
            predicciones,
            tr_global,
            representantes,
            total_notfallen=total_notfallen,
            presupuesto_total=FP_PRESUPUESTO_TOTAL,
        )
        seleccionados.append(config_id)
        folds_test_global.append(te_global)
        folds_info.append(
            {
                "fold": k,
                "n_train": len(tr_global),
                "n_test": len(te_global),
                "n_fall_test": sum(1 for i in te_global if y_true[i] is True),
                "n_notfallen_test": sum(1 for i in te_global if y_true[i] is False),
                "n_grupos_test": len({grupos[i] for i in te_global}),
                "grupos_test": sorted({grupos[i] for i in te_global}),
                "presupuesto_fp_inner": presupuesto,
                "seleccion": {
                    "config_id": config_id,
                    "stage": fuente_por_config[config_id]["stage"],
                    "overlay": fuente_por_config[config_id]["overlay"],
                },
                "metricas_inner": metricas_inner,
            }
        )

    n_eventos = len(y_true)
    oof = ensamblar_oof(n_eventos, folds_test_global, seleccionados, predicciones)
    sin_prediccion = [i for i in indices_anotados if oof[i] is None]
    if sin_prediccion:
        raise AssertionError(
            f"{len(sin_prediccion)} eventos anotados sin prediccion OOF"
        )

    y_sub = [y_true[i] for i in indices_anotados]
    pooled = calcular_metricas(y_sub, [oof[i] for i in indices_anotados])
    baseline = calcular_metricas(y_sub, [pred_baseline[i] for i in indices_anotados])
    disc = discordantes(y_true, oof, pred_baseline, indices_anotados)
    boot = bootstrap_por_grupos(grupos, y_true, oof, pred_baseline, indices_anotados)

    criterio_fp = pooled["fp"] <= FP_PRESUPUESTO_TOTAL
    criterio_ganancia = disc["net_tp_gain"] >= 8
    criterio_ci = boot["ci95_delta_recall"][0] is not None and boot["ci95_delta_recall"][0] > 0
    resultado["folds"] = folds_info
    resultado["pooled_oof"] = pooled
    resultado["baseline_mismos_eventos"] = baseline
    resultado["delta"] = {
        "recall_delta": pooled["recall"] - baseline["recall"],
        "precision_delta": pooled["precision"] - baseline["precision"],
        "specificity_delta": pooled["specificity"] - baseline["specificity"],
        "fp_delta": pooled["fp"] - baseline["fp"],
        "tp_delta": pooled["tp"] - baseline["tp"],
    }
    resultado["discordantes"] = disc
    resultado["bootstrap_grupos"] = boot
    resultado["gate_detector"] = {
        "criterio_fp_le_60": {
            "valor": pooled["fp"],
            "umbral": "<= 60",
            "pasa": criterio_fp,
        },
        "criterio_net_tp_gain_ge_8": {
            "valor": disc["net_tp_gain"],
            "umbral": ">= 8",
            "pasa": criterio_ganancia,
        },
        "criterio_ci95_recall_delta_mayor_0": {
            "valor_limite_inferior": boot["ci95_delta_recall"][0],
            "umbral": "> 0",
            "pasa": criterio_ci,
        },
        "guarda_permanencia": "O6 pendiente (no evaluada en O5)",
        "veredicto_detector": bool(criterio_fp and criterio_ganancia and criterio_ci),
    }
    return resultado, oof


# ---------------------------------------------------------------------------
# Data loading / joining (asserts the 670/670 join in metadata.event_ids order)
# ---------------------------------------------------------------------------

def _leer_cabeceras_cache(cache_root, cache_id):
    train_dir = Path(cache_root) / cache_id / "train"
    paths = sorted(train_dir.rglob("*.jsonl"))
    cabeceras = {}
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            primera = fh.readline()
        header = json.loads(primera)
        cabeceras[header["event_id"]] = header
    return cabeceras, len(paths)


def cargar_datos():
    """Load predictions, calibracion labels and cache headers joined by event_id.

    Every array is aligned to ``metadata.event_ids`` order from the
    predictions file (the only order used downstream).
    """
    with PREDICCIONES_PATH.open(encoding="utf-8") as fh:
        datos_pred = json.load(fh)
    metadata = datos_pred["metadata"]
    event_ids = metadata["event_ids"]
    predicciones = datos_pred["predicciones"]
    fuente = metadata["fuente_por_config"]

    if len(event_ids) != 670 or len(set(event_ids)) != 670:
        raise AssertionError("metadata.event_ids debe contener 670 ids unicos")
    if BASELINE_CONFIG_ID not in fuente:
        raise AssertionError("la baseline congelada no esta en fuente_por_config")
    if fuente[BASELINE_CONFIG_ID]["overlay"] != {}:
        raise AssertionError("la baseline congelada debe tener overlay {}")
    for config_id, vector in predicciones.items():
        if len(vector) != len(event_ids):
            raise AssertionError(f"vector de longitud inesperada en {config_id}")

    with CALIBRACION_PATH.open(encoding="utf-8") as fh:
        calibracion = json.load(fh)
    eventos_cal = calibracion["eventos_por_variante"][VARIANTE_CALIBRACION]
    por_evento_cal = {e["event_id"]: e for e in eventos_cal}
    if set(por_evento_cal) != set(event_ids) or len(por_evento_cal) != 670:
        raise AssertionError("la calibracion no cubre los 670 event_ids")

    cabeceras, n_ficheros = _leer_cabeceras_cache(
        metadata["cache_root"], metadata["cache_id"]
    )
    if set(cabeceras) != set(event_ids) or len(cabeceras) != 670:
        raise AssertionError("las cabeceras de cache no cubren los 670 event_ids")

    labels = []
    datasets = []
    grupos_g1 = []
    claves_g2 = []
    discrepancias = 0
    for event_id in event_ids:
        cal = por_evento_cal[event_id]
        cab = cabeceras[event_id]
        if cal["label"] != cab["label"] or cal["dataset"] != cab["dataset"]:
            discrepancias += 1
        labels.append(cal["label"])
        datasets.append(cal["dataset"])
        grupos_g1.append(cab["group"])
        claves_g2.append(clave_g2(event_id, cal["dataset"], cab["group"]))
    if discrepancias:
        raise AssertionError(
            f"{discrepancias} eventos con label/dataset distinto entre "
            "calibracion y cabecera de cache"
        )

    y_true = []
    for label in labels:
        if label == "fall":
            y_true.append(True)
        elif label == "not_fallen":
            y_true.append(False)
        elif label == "mixed":
            y_true.append(None)
        else:
            raise AssertionError(f"label desconocida: {label}")

    indices_anotados = [i for i, y in enumerate(y_true) if y is not None]
    return {
        "metadata_predicciones": metadata,
        "event_ids": event_ids,
        "predicciones": predicciones,
        "fuente_por_config": fuente,
        "labels": labels,
        "datasets": datasets,
        "grupos_g1": grupos_g1,
        "claves_g2": claves_g2,
        "y_true": y_true,
        "indices_anotados": indices_anotados,
        "n_ficheros_cache": n_ficheros,
        "cache_id": metadata["cache_id"],
    }


def _resumen_grupos(claves, datasets, labels):
    por_clave = {}
    for clave, dataset, label in zip(claves, datasets, labels):
        entrada = por_clave.setdefault(
            clave,
            {
                "clave": clave,
                "datasets": set(),
                "n": 0,
                "n_fall": 0,
                "n_not_fallen": 0,
                "n_mixed": 0,
            },
        )
        entrada["datasets"].add(dataset)
        entrada["n"] += 1
        entrada[f"n_{label}"] += 1
    resumen = []
    for clave in sorted(por_clave):
        e = por_clave[clave]
        resumen.append(
            {
                "clave": clave,
                "datasets": sorted(e["datasets"]),
                "n": e["n"],
                "n_fall": e["n_fall"],
                "n_not_fallen": e["n_not_fallen"],
                "n_mixed": e["n_mixed"],
            }
        )
    return resumen


def main():
    datos = cargar_datos()
    event_ids = datos["event_ids"]
    y_true = datos["y_true"]
    predicciones = datos["predicciones"]
    fuente = datos["fuente_por_config"]
    indices_anotados = datos["indices_anotados"]
    n_notfallen_total = sum(1 for y in y_true if y is False)

    pred_baseline = predicciones[BASELINE_CONFIG_ID]
    y_sub = [y_true[i] for i in indices_anotados]
    metricas_baseline = calcular_metricas(
        y_sub, [pred_baseline[i] for i in indices_anotados]
    )
    registradas = fuente[BASELINE_CONFIG_ID]["metricas"]
    for clave in ("tp", "fp", "fn", "tn"):
        if metricas_baseline[clave] != registradas[clave]:
            raise AssertionError(
                f"baseline recalculada {clave}={metricas_baseline[clave]} != "
                f"registrada {registradas[clave]}"
            )

    # G1 groups must be nested in a single dataset.
    grupo_a_datasets = {}
    for grupo, dataset in zip(datos["grupos_g1"], datos["datasets"]):
        grupo_a_datasets.setdefault(grupo, set()).add(dataset)
    grupos_multidataset = {
        g: sorted(ds) for g, ds in grupo_a_datasets.items() if len(ds) > 1
    }
    if grupos_multidataset:
        raise AssertionError(f"grupos G1 en varios datasets: {grupos_multidataset}")

    colapso = colapsar_duplicados(predicciones, fuente)
    representantes = colapso["representantes"]

    res_g1, oof_g1 = ejecutar_validacion(
        "G1 (grupo de cabecera de cache)",
        datos["grupos_g1"],
        y_true,
        indices_anotados,
        predicciones,
        representantes,
        fuente,
        pred_baseline,
        n_notfallen_total,
    )
    if not res_g1["viable"]:
        raise AssertionError(f"folds G1 no viables: {res_g1['problemas_por_fold']}")

    res_g2, _oof_g2 = ejecutar_validacion(
        "G2 (actor estricto, sensibilidad)",
        datos["claves_g2"],
        y_true,
        indices_anotados,
        predicciones,
        representantes,
        fuente,
        pred_baseline,
        n_notfallen_total,
    )

    # In-sample contrast (optimistic): best representative at FP <= 60 on all
    # scored events, selected with the same rule over the full scored set.
    id_insample, metricas_insample, presupuesto_total = (
        seleccionar_configuracion_interna(
            y_true,
            predicciones,
            indices_anotados,
            representantes,
            total_notfallen=n_notfallen_total,
            presupuesto_total=FP_PRESUPUESTO_TOTAL,
        )
    )
    contraste = {
        "nota": "optimista (seleccion sobre los mismos eventos evaluados); "
        "no es evidencia de aceptacion",
        "config_id": id_insample,
        "stage": fuente[id_insample]["stage"],
        "overlay": fuente[id_insample]["overlay"],
        "presupuesto_fp": presupuesto_total,
        "metricas": metricas_insample,
        "brecha_recall_vs_oof_g1": metricas_insample["recall"]
        - res_g1["pooled_oof"]["recall"],
        "brecha_fp_vs_oof_g1": metricas_insample["fp"] - res_g1["pooled_oof"]["fp"],
    }

    # Per-dataset pooled-OOF metrics (G1), with the baseline on the same events.
    por_dataset = {}
    for dataset in sorted(set(datos["datasets"])):
        idx = [
            i
            for i in indices_anotados
            if datos["datasets"][i] == dataset
        ]
        if not idx:
            continue
        por_dataset[dataset] = {
            "n_anotados": len(idx),
            "oof_g1": calcular_metricas(
                [y_true[i] for i in idx], [oof_g1[i] for i in idx]
            ),
            "baseline": calcular_metricas(
                [y_true[i] for i in idx], [pred_baseline[i] for i in idx]
            ),
        }

    # G2 merges: which G1 groups share each FallVision actor cluster.
    fusiones_g2 = {}
    for evento, grupo, clave, dataset in zip(
        event_ids, datos["grupos_g1"], datos["claves_g2"], datos["datasets"]
    ):
        if dataset == "fallvision":
            fusiones_g2.setdefault(clave, set()).add(grupo)
    fusiones_g2 = {
        clave: sorted(grupos) for clave, grupos in sorted(fusiones_g2.items())
    }

    resumen_g1 = _resumen_grupos(datos["grupos_g1"], datos["datasets"], datos["labels"])
    resumen_g2 = _resumen_grupos(datos["claves_g2"], datos["datasets"], datos["labels"])

    salida = {
        "metadata": {
            "descripcion": "O5 (S25/T42) validacion agrupada anidada sobre las "
            "predicciones por evento registradas en O4; solo train; sin replay "
            "del motor ni inferencia",
            "cobertura_S": "S25 O5 unicamente (la guarda de permanencia es O6 "
            "y no se implementa ni se evalua aqui)",
            "fuentes": {
                "predicciones": str(PREDICCIONES_PATH.relative_to(REPO_ROOT)),
                "calibracion": str(CALIBRACION_PATH.relative_to(REPO_ROOT)),
                "variante_calibracion": VARIANTE_CALIBRACION,
                "cache_id": datos["cache_id"],
                "n_ficheros_cache": datos["n_ficheros_cache"],
            },
            "orden_eventos": "metadata.event_ids de predicciones_por_config_s24.json "
            "(unico orden usado en todos los vectores)",
            "uniones_verificadas": {
                "n_eventos": len(event_ids),
                "event_ids_unicos": len(set(event_ids)),
                "calibracion_cubre_670": True,
                "cabeceras_cache_cubren_670": True,
                "label_dataset_calibracion_igual_cabecera": True,
            },
            "conteos": {
                "n_fall": sum(1 for y in y_true if y is True),
                "n_not_fallen": n_notfallen_total,
                "n_mixed_excluidos": sum(1 for y in y_true if y is None),
                "n_anotados": len(indices_anotados),
            },
            "baseline_congelada": {
                "config_id": BASELINE_CONFIG_ID,
                "overlay": fuente[BASELINE_CONFIG_ID]["overlay"],
                "stage": fuente[BASELINE_CONFIG_ID]["stage"],
                "metricas_recalculadas_anotados": metricas_baseline,
                "metricas_registradas_fuente": registradas,
            },
            "semillas": {"splitter": SEMILLA, "bootstrap": SEMILLA},
            "protocolo": {
                "colapso": "un representante por vector de prediccion distinto "
                "(etapa A>B>C, luego config_id menor)",
                "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True, "
                "random_state=20261211) sobre eventos anotados",
                "seleccion_interna": "fp_inner <= round(60*n_notfallen_inner/259); "
                "max recall, desempate precision mayor, fp menor, config_id menor",
                "bootstrap": "2000 resamples de grupos con reposicion, semilla "
                "20261211, IC95 percentil por interpolacion lineal",
                "gate_detector": "FP pooled <=60 AND ganancia neta TP >=8 AND "
                "limite inferior IC95 del delta recall >0 (sin cambios)",
            },
        },
        "colapso_duplicados": {
            "n_configuraciones": len(predicciones),
            "n_representativas": len(representantes),
            "n_grupos_colapsados": colapso["n_grupos_colapsados"],
            "n_grupos_singleton": colapso["n_grupos_singleton"],
            "nota_conteo": "el conteo observado es el registrado aqui; difiere "
            "de la expectativa previa (101) porque hay mas vectores identicos "
            "que los 3 pares A/C previstos (overlays sin efecto sobre la "
            "cache repiten el vector baseline u otros)",
            "grupos_con_duplicados": [
                g for g in colapso["grupos"] if len(g["miembros"]) > 1
            ],
            "representantes": representantes,
        },
        "agrupaciones": {
            "G1": {
                "definicion": "campo group de la primera linea (cabecera) de "
                "cada fichero .jsonl de la cache definitiva",
                "n_grupos_eventos": len(resumen_g1),
                "n_grupos_anotados": len(
                    {datos["grupos_g1"][i] for i in indices_anotados}
                ),
                "grupos": resumen_g1,
            },
            "G2": {
                "definicion": "FallVision: (fallvision, token de actor) extraido "
                "del event_id (dos letras separadas por '_' al inicio del ultimo "
                "componente separado por '__', p.ej. B_N); resto de datasets: "
                "(dataset, group) de G1",
                "regla_extraccion_actor": "regex ^([A-Z]+_[A-Z]+)(?:_|$) sobre "
                "event_id.rsplit('__',1)[-1] solo si dataset=='fallvision'",
                "n_clusters_eventos": len(resumen_g2),
                "n_clusters_anotados": len(
                    {datos["claves_g2"][i] for i in indices_anotados}
                ),
                "fusiones_fallvision": fusiones_g2,
                "clusters": resumen_g2,
            },
        },
        "validacion_G1": res_g1,
        "validacion_G2_sensibilidad": res_g2,
        "contraste_in_sample": contraste,
        "por_dataset_oof_g1": por_dataset,
        "limitaciones": [
            "Splitter sobre eventos anotados: los 18 mixed (grupo caidas, solo "
            "mixed) quedan fuera de los folds, del OOF y del bootstrap.",
            "Token de actor G2 inferido del patron de event_id de FallVision "
            "(1 token por grupo G1 verificado en los datos); no contrastado "
            "con un registro externo de actores.",
            "Una sola semilla de splitter (20261211): la composicion de folds "
            "y las selecciones pueden variar con otra semilla.",
            "El YOLO especializado se entreno con este mismo reparto train: "
            "la validacion agrupa la seleccion de reglas, no es una evaluacion "
            "independiente del modelo ni rendimiento de campo.",
            "Gate aqui = parte detector de S25; la guarda de permanencia "
            "(217 IDs fijos) es O6 y queda pendiente.",
            "El contraste in-sample es optimista por construccion y no cuenta "
            "como evidencia de aceptacion.",
        ],
    }

    SALIDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SALIDA_PATH.open("w", encoding="utf-8") as fh:
        json.dump(salida, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    _imprimir_resumen(salida, colapso)
    return salida


def _imprimir_resumen(salida, colapso):
    print("=== O5 validacion agrupada anidada (S25/T42) ===")
    print(
        f"colapso: {colapso['n_grupos_colapsados'] + colapso['n_grupos_singleton']} "
        f"vectores distintos -> {len(colapso['representantes'])} representantes "
        f"(de {len(colapso['mapa'])} configs); "
        f"grupos con duplicados: {colapso['n_grupos_colapsados']}"
    )
    for nombre_clave in ("validacion_G1", "validacion_G2_sensibilidad"):
        res = salida[nombre_clave]
        etiqueta = "G1" if nombre_clave == "validacion_G1" else "G2 (sensibilidad)"
        print(f"-- {etiqueta}: viable={res['viable']}")
        if not res["viable"]:
            for p in res["problemas_por_fold"]:
                if p["problemas"]:
                    print(f"   fold {p['fold']} problemas: {p['problemas']}")
            continue
        for fold in res["folds"]:
            sel = fold["seleccion"]
            print(
                f"   fold {fold['fold']}: test n={fold['n_test']} "
                f"(fall={fold['n_fall_test']}, nf={fold['n_notfallen_test']}, "
                f"grupos={fold['n_grupos_test']}) "
                f"-> {sel['config_id'][:8]} overlay={sel['overlay']} "
                f"inner tp/fp/fn/tn={fold['metricas_inner']['tp']}/"
                f"{fold['metricas_inner']['fp']}/{fold['metricas_inner']['fn']}/"
                f"{fold['metricas_inner']['tn']} (budget FP<={fold['presupuesto_fp_inner']})"
            )
        pooled = res["pooled_oof"]
        base = res["baseline_mismos_eventos"]
        disc = res["discordantes"]
        boot = res["bootstrap_grupos"]
        gate = res["gate_detector"]
        print(
            f"   pooled OOF tp/fp/fn/tn={pooled['tp']}/{pooled['fp']}/{pooled['fn']}/"
            f"{pooled['tn']} P={pooled['precision']:.4f} R={pooled['recall']:.4f} "
            f"Sp={pooled['specificity']:.4f} F1={pooled['f1']:.4f} "
            f"F2={pooled['f2']:.4f} F3={pooled['f3']:.4f}"
        )
        print(
            f"   baseline   tp/fp/fn/tn={base['tp']}/{base['fp']}/{base['fn']}/"
            f"{base['tn']} P={base['precision']:.4f} R={base['recall']:.4f}"
        )
        print(
            f"   discordantes fall: ganados={disc['ganancia_tp_fall']} "
            f"perdidos={disc['perdida_tp_fall']} neto={disc['net_tp_gain']}; "
            f"FP nuevos={disc['nuevos_fp']} removidos={disc['fp_removidos']} "
            f"deltaFP={disc['fp_delta']}"
        )
        print(
            f"   bootstrap IC95 delta recall={boot['ci95_delta_recall']} "
            f"delta FP={boot['ci95_delta_fp']}"
        )
        print(
            f"   GATE detector: FP<=60 {gate['criterio_fp_le_60']['pasa']} "
            f"(valor={gate['criterio_fp_le_60']['valor']}); "
            f"netoTP>=8 {gate['criterio_net_tp_gain_ge_8']['pasa']} "
            f"(valor={gate['criterio_net_tp_gain_ge_8']['valor']}); "
            f"IC95lo>0 {gate['criterio_ci95_recall_delta_mayor_0']['pasa']} "
            f"(valor={gate['criterio_ci95_recall_delta_mayor_0']['valor_limite_inferior']}); "
            f"veredicto={gate['veredicto_detector']}"
        )
    contraste = salida["contraste_in_sample"]
    print(
        f"in-sample (optimista): {contraste['config_id'][:8]} overlay={contraste['overlay']} "
        f"tp/fp/fn/tn={contraste['metricas']['tp']}/{contraste['metricas']['fp']}/"
        f"{contraste['metricas']['fn']}/{contraste['metricas']['tn']} "
        f"R={contraste['metricas']['recall']:.4f}; brecha vs OOF G1: "
        f"dR={contraste['brecha_recall_vs_oof_g1']:.4f} dFP={contraste['brecha_fp_vs_oof_g1']}"
    )
    print(f"salida: {SALIDA_PATH}")


if __name__ == "__main__":
    main()
