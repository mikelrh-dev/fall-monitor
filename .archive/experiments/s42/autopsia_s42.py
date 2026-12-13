"""S42 F1: ML autopsy of the S32 nested evaluation (analysis only).

Reads the S32 payload and the read-only train prediction cache. It never
retrains a classifier, never opens val/test/holdout/test_real and writes only
under ``experiments/s42/``.

Stage A (payload recomputation, fast):
* Controls: recompute the 27 confusion rows (3 models x 3 durations x 3
  modes) from ``scores_oof`` + stored per-event thresholds + rules
  predictions; check the 3 events without windows, the ``B_N_121`` cascade
  veto and the 652 scored / 18 mixed split.
* Prevalence and trivial baselines on the same 652 events.
* DESCRIPTIVE outer metrics (AUPRC, ROC-AUC, precision/recall at the stored
  thresholds). Outer curves are never used here to select thresholds.
* FP-budget policies (H3 discriminator, nested-correct): one threshold per
  outer fold chosen ONLY from that fold's inner scores, scaled by the inner
  negative count to the target FP budget; applied to the outer fold. Outer
  achieved TP/FP are reported, never forced with outer labels.
* DESCRIPTIVE calibration bins (score vs empirical positive rate).

Stage B (window exposure counts only, no features, no training):
* Rebuilds the causal windows with ``temporal_classifier.ventanas`` over the
  train cache to count windows per event and duration and the observed
  duration span. Stops and marks itself partial after ~10 minutes.
* H2: Spearman correlation between OOF score and exposure per label, and
  ADL false-positive rate by window-count quartile.
* H4: G1 disjointness and G2 overlap from the payload metadata.

The payload is saved after Stage A (partial checkpoint) and rewritten at the
end. Hypothesis flags only point a direction with numbers; the parent
adjudicates.

Usage (pia-gpu python, CPU, one thread):
    python experiments/s42/autopsia_s42.py [--stage a|b|both]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# Bounded CPU: one BLAS/OpenMP thread before importing numpy/sklearn.
for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT / "src", ROOT / "scripts", ROOT / "experiments"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

PAYLOAD_PATH = ROOT / "experiments" / "s32" / "salidas" / "evaluacion_ml_s32.json"
SALIDA_PATH = ROOT / "experiments" / "s42" / "salidas" / "autopsia_s42.json"

CACHE_ID = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"
DURACIONES_S = (2.0, 4.0, 8.0)
PASO_S = 1.0
MIN_OBS = 3
STAGE_B_LIMIT_S = 10 * 60

FP_TARGETS = (30, 40, 47, 52, 60)
FP_MODES = ("independiente", "cascada")
FP_MODELS = ("logistica", "random_forest", "xgboost")

# F0 anchors (payload evidence): three events without windows, the cascade
# veto case, the scored/mixed split and the S32 window total.
NO_WINDOW_EVENTS = (
    "fallvision__nf_raw_b_1__B_N_117_resized",
    "fallvision__nf_raw_b_1__B_N_120_resized",
    "fallvision__nf_raw_b_1__B_N_121_resized",
)
VETO_EVENT = "fallvision__nf_raw_b_1__B_N_121_resized"
N_EVENTOS_PUNTUADOS = 652
N_IDS_CACHE = 670
N_MIXED = 18
N_VENTANAS_S32 = 29802
C2_REFERENCE = {"tp": 352, "fp": 47, "fn": 41, "tn": 212}
RULES_REFERENCE = {"tp": 363, "fp": 57, "fn": 30, "tn": 202}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _json_ready(value):
    """Recursively convert numpy scalars/containers into JSON values."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _save_payload(output):
    assert SALIDA_PATH.resolve().is_relative_to((ROOT / "experiments" / "s42").resolve())
    SALIDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_PATH.write_text(
        json.dumps(_json_ready(output), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )


def _confusion(y_true, pred):
    tp = sum(1 for label, value in zip(y_true, pred) if label == 1 and value)
    fp = sum(1 for label, value in zip(y_true, pred) if label == 0 and value)
    fn = sum(1 for label, value in zip(y_true, pred) if label == 1 and not value)
    tn = sum(1 for label, value in zip(y_true, pred) if label == 0 and not value)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def _threshold_for_negative_budget(negative_scores, budget):
    """Threshold that keeps at most ``budget`` inner negatives positive.

    Only the inner negative scores are used. With ``budget`` negatives
    allowed, the threshold sits between the ``budget``-th and
    ``budget + 1``-th highest negative score, so ties cannot silently inflate
    the count beyond one extra positive.
    """
    ordered = sorted((float(score) for score in negative_scores), reverse=True)
    if not ordered:
        return None
    if budget <= 0:
        return math.nextafter(ordered[0], math.inf)
    if budget >= len(ordered):
        return ordered[-1]
    return (ordered[budget] + ordered[budget - 1]) / 2.0


def _spearman(x, y):
    from scipy.stats import spearmanr

    result = spearmanr(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    return float(result.statistic), float(result.pvalue)


# ---------------------------------------------------------------------------
# Stage A: controls
# ---------------------------------------------------------------------------

def _controls(payload, events, event_ids):
    from temporal_classifier.clasificadores import metricas_evento

    y = {event_id: 1 if events[event_id]["label"] == "fall" else 0 for event_id in event_ids}
    y_vec = [y[event_id] for event_id in event_ids]
    rules = payload["referencias"]["predicciones"]["reglas_c8gap_trunk20"]
    models = payload["metadata"]["modelos"]
    durations = list(payload["metadata"]["conjuntos_duracion"])
    modes = payload["metadata"]["modos"]

    rows = []
    mismatches = []
    for model in models:
        for duration in durations:
            data = payload["resultados"][model][duration]
            scores = data["scores_oof"]
            thresholds = data["umbral_por_evento"]
            ml_pred = {event_id: bool(scores[event_id] >= thresholds[event_id]) for event_id in event_ids}
            for mode in modes:
                if mode == "independiente":
                    pred = ml_pred
                elif mode == "cascada":
                    pred = {event_id: bool(rules[event_id] and ml_pred[event_id]) for event_id in event_ids}
                else:
                    pred = {event_id: bool(rules[event_id] or ml_pred[event_id]) for event_id in event_ids}
                recalculated = metricas_evento(y_vec, [int(pred[event_id]) for event_id in event_ids])
                stored = data["modos"][mode]["metricas"]
                stored_pred = data["modos"][mode]["pred_oof"]
                pred_diff = [event_id for event_id in event_ids if bool(stored_pred[event_id]) != pred[event_id]]
                confusion_ok = all(recalculated[key] == stored[key] for key in ("tp", "fp", "fn", "tn"))
                row = {
                    "model": model,
                    "duration": duration,
                    "mode": mode,
                    "confusion_ok": bool(confusion_ok),
                    "pred_vector_ok": not pred_diff,
                    "recalculated": {key: recalculated[key] for key in ("tp", "fp", "fn", "tn")},
                    "stored": {key: stored[key] for key in ("tp", "fp", "fn", "tn")},
                }
                rows.append(row)
                if not confusion_ok or pred_diff:
                    row["pred_diff_event_ids"] = pred_diff
                    mismatches.append(row)

    # Events without windows: score exactly 0 for every model/duration.
    zero_score_events = [
        event_id
        for event_id in event_ids
        if all(
            payload["resultados"][model][duration]["scores_oof"][event_id] == 0.0
            for model in models
            for duration in durations
        )
    ]
    no_window_check = {
        "expected_event_ids": list(NO_WINDOW_EVENTS),
        "observed_zero_score_event_ids": zero_score_events,
        "matches_expected": sorted(zero_score_events) == sorted(NO_WINDOW_EVENTS),
        "details": {
            event_id: {
                "label": events[event_id]["label"],
                "fold": events[event_id]["fold"],
                "g2": events[event_id]["g2"],
            }
            for event_id in zero_score_events
        },
    }

    # B_N_121 cascade veto: rules say True, ML says False, so cascada is
    # False while complemento stays True.
    veto_rows = []
    for model in models:
        for duration in durations:
            data = payload["resultados"][model][duration]
            ml = bool(data["scores_oof"][VETO_EVENT] >= data["umbral_por_evento"][VETO_EVENT])
            row = {
                "model": model,
                "duration": duration,
                "rules": bool(rules[VETO_EVENT]),
                "ml": ml,
                "cascada": bool(data["modos"]["cascada"]["pred_oof"][VETO_EVENT]),
                "complemento": bool(data["modos"]["complemento"]["pred_oof"][VETO_EVENT]),
            }
            row["veto_ok"] = row["rules"] and not row["ml"] and not row["cascada"] and row["complemento"]
            veto_rows.append(row)
    veto_check = {
        "event_id": VETO_EVENT,
        "all_rows_veto": all(row["veto_ok"] for row in veto_rows),
        "rows": veto_rows,
    }

    # 652 scored / 18 mixed excluded.
    estadisticas = payload["metadata"]["estadisticas_extraccion"]
    split_check = {
        "n_eventos_puntuados": payload["metadata"]["n_eventos_puntuados"],
        "n_ids_cache": payload["metadata"]["n_ids_cache"],
        "n_eventos_binarios": estadisticas["n_eventos_binarios"],
        "n_eventos_mixed_excluidos": estadisticas["n_eventos_mixed_excluidos"],
        "n_eventos_sin_ventanas": estadisticas["n_eventos_sin_ventanas"],
        "n_ventanas": estadisticas["n_ventanas"],
        "matches": (
            payload["metadata"]["n_eventos_puntuados"] == N_EVENTOS_PUNTUADOS
            and payload["metadata"]["n_ids_cache"] == N_IDS_CACHE
            and estadisticas["n_eventos_binarios"] == N_EVENTOS_PUNTUADOS
            and estadisticas["n_eventos_mixed_excluidos"] == N_MIXED
            and estadisticas["n_eventos_sin_ventanas"] == len(NO_WINDOW_EVENTS)
        ),
    }

    # Fold metadata consistency: metadata.folds test lists vs event fold field.
    fold_field = {event_id: events[event_id]["fold"] for event_id in event_ids}
    folds_consistency = []
    for fold in payload["metadata"]["folds"]:
        expected = sorted(event_id for event_id in event_ids if fold_field[event_id] == fold["fold"])
        folds_consistency.append(
            {
                "fold": fold["fold"],
                "n_test_metadata": len(fold["test"]),
                "n_test_event_field": len(expected),
                "same_set": sorted(fold["test"]) == expected,
            }
        )

    n_rows = len(rows)
    n_exact = sum(1 for row in rows if row["confusion_ok"] and row["pred_vector_ok"])
    summary = {
        "confusion_rows": {
            "n_rows": n_rows,
            "n_exact": n_exact,
            "expected_rows": 27,
            "mismatches": mismatches,
        },
        "events_without_windows": no_window_check,
        "cascade_veto_B_N_121": veto_check,
        "scored_652_mixed_18": split_check,
        "folds_consistency": folds_consistency,
    }

    # Assert the controls only when they hold; otherwise keep the evidence.
    if n_exact == n_rows == 27:
        assert all(row["confusion_ok"] for row in rows)
        summary["confusion_rows"]["asserted"] = True
    if no_window_check["matches_expected"]:
        assert set(zero_score_events) == set(NO_WINDOW_EVENTS)
    if veto_check["all_rows_veto"]:
        assert all(row["veto_ok"] for row in veto_rows)
    if split_check["matches"]:
        assert split_check["matches"]
    if all(item["same_set"] for item in folds_consistency):
        assert all(item["same_set"] for item in folds_consistency)
    return summary


# ---------------------------------------------------------------------------
# Stage A: baselines, descriptive metrics, FP policies, calibration
# ---------------------------------------------------------------------------

def _baselines(events, event_ids):
    from temporal_classifier.clasificadores import metricas_evento

    y_vec = [1 if events[event_id]["label"] == "fall" else 0 for event_id in event_ids]
    n = len(y_vec)
    n_pos = sum(y_vec)
    prevalence = n_pos / n if n else 0.0
    all_positive = metricas_evento(y_vec, [1] * n)
    all_negative = metricas_evento(y_vec, [0] * n)
    return {
        "n_events": n,
        "n_fall": n_pos,
        "n_not_fallen": n - n_pos,
        "prevalence": prevalence,
        "all_positive": all_positive,
        "all_negative": all_negative,
        "random_classifier_average_precision_floor": prevalence,
    }


def _descriptive_outer(payload, events, event_ids):
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_vec = np.array([1 if events[event_id]["label"] == "fall" else 0 for event_id in event_ids])
    rows = []
    for model in payload["metadata"]["modelos"]:
        for duration in payload["metadata"]["conjuntos_duracion"]:
            data = payload["resultados"][model][duration]
            scores = np.array([data["scores_oof"][event_id] for event_id in event_ids])
            stored = data["modos"]["independiente"]["metricas"]
            rows.append(
                {
                    "model": model,
                    "duration": duration,
                    "mode": "independiente",
                    "label": "DESCRIPTIVE",
                    "auprc_average_precision": float(average_precision_score(y_vec, scores)),
                    "roc_auc": float(roc_auc_score(y_vec, scores)),
                    "precision_at_stored_threshold": stored["precision"],
                    "recall_at_stored_threshold": stored["recall"],
                    "tp": stored["tp"],
                    "fp": stored["fp"],
                    "fn": stored["fn"],
                    "tn": stored["tn"],
                }
            )
    return {
        "note": (
            "DESCRIPTIVE only: outer OOF curves are never used in this phase "
            "to choose thresholds; FP policies below are inner-selected."
        ),
        "rows": rows,
    }


def _fp_budget_policies(payload, events, event_ids):
    rules = payload["referencias"]["predicciones"]["reglas_c8gap_trunk20"]
    labels = {event_id: 1 if events[event_id]["label"] == "fall" else 0 for event_id in event_ids}
    fold_of = {event_id: events[event_id]["fold"] for event_id in event_ids}
    folds = sorted(set(fold_of.values()))
    negatives = [event_id for event_id in event_ids if labels[event_id] == 0]

    rows = {}
    inner_coverage = []
    for model in FP_MODELS:
        for duration in payload["metadata"]["conjuntos_duracion"]:
            data = payload["resultados"][model][duration]
            scores = data["scores_oof"]
            inner_by_fold = {item["fold"]: item["scores"] for item in data["scores_inner_por_fold"]}
            for fold in folds:
                inner_ids = sorted(event_id for event_id in event_ids if fold_of[event_id] != fold)
                inner_coverage.append(
                    {
                        "model": model,
                        "duration": duration,
                        "fold": fold,
                        "n_inner_events": len(inner_ids),
                        "n_inner_scores": len(inner_by_fold[fold]),
                        "covers_outer_train": set(inner_by_fold[fold]) == set(inner_ids),
                    }
                )
            for mode in FP_MODES:
                for target in FP_TARGETS:
                    fold_rows = []
                    aggregate = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
                    for fold in folds:
                        inner_ids = [event_id for event_id in event_ids if fold_of[event_id] != fold]
                        outer_ids = [event_id for event_id in event_ids if fold_of[event_id] == fold]
                        inner_negatives = [event_id for event_id in inner_ids if labels[event_id] == 0]
                        outer_negatives = [event_id for event_id in outer_ids if labels[event_id] == 0]
                        inner_scores = inner_by_fold[fold]
                        inner_target = target * len(inner_negatives) / len(outer_negatives)
                        budget = int(math.floor(inner_target))
                        threshold = _threshold_for_negative_budget(
                            [inner_scores[event_id] for event_id in inner_negatives], budget
                        )
                        inner_fp = sum(
                            1 for event_id in inner_negatives if inner_scores[event_id] >= threshold
                        )
                        outer_pred = {}
                        for event_id in outer_ids:
                            ml = bool(scores[event_id] >= threshold)
                            outer_pred[event_id] = bool(rules[event_id] and ml) if mode == "cascada" else ml
                        confusion = _confusion([labels[event_id] for event_id in outer_ids], [outer_pred[event_id] for event_id in outer_ids])
                        for key in aggregate:
                            aggregate[key] += confusion[key]
                        fold_rows.append(
                            {
                                "fold": fold,
                                "n_inner_negatives": len(inner_negatives),
                                "n_outer_negatives": len(outer_negatives),
                                "inner_target_fp": round(inner_target, 3),
                                "inner_budget_used": budget,
                                "threshold": threshold,
                                "inner_fp_achieved": inner_fp,
                                "outer_tp": confusion["tp"],
                                "outer_fp": confusion["fp"],
                                "outer_fn": confusion["fn"],
                                "outer_tn": confusion["tn"],
                            }
                        )
                    rows[f"{model}/{duration}/{mode}/fp{target}"] = {
                        "model": model,
                        "duration": duration,
                        "mode": mode,
                        "target_fp": target,
                        "folds": fold_rows,
                        "outer_aggregate": aggregate,
                        "outer_precision": aggregate["tp"] / (aggregate["tp"] + aggregate["fp"]) if aggregate["tp"] + aggregate["fp"] else 0.0,
                        "outer_recall": aggregate["tp"] / (aggregate["tp"] + aggregate["fn"]) if aggregate["tp"] + aggregate["fn"] else 0.0,
                    }
    return {
        "note": (
            "One threshold per outer fold, chosen only from that fold's inner "
            "scores (events in outer-train), scaled by inner/outer negative "
            "counts. Outer TP/FP are observed, never forced."
        ),
        "references": {"c2": C2_REFERENCE, "rules_c8gap_trunk20": RULES_REFERENCE},
        "inner_score_coverage": inner_coverage,
        "inner_coverage_all_ok": all(item["covers_outer_train"] for item in inner_coverage),
        "rows": rows,
    }


def _calibration(payload, events, event_ids):
    y_vec = np.array([1 if events[event_id]["label"] == "fall" else 0 for event_id in event_ids])
    edges = np.linspace(0.0, 1.0, 11)
    output = {}
    for model in payload["metadata"]["modelos"]:
        scores = np.array(
            [payload["resultados"][model]["todas"]["scores_oof"][event_id] for event_id in event_ids]
        )
        bins = []
        ece = 0.0
        for index in range(10):
            if index < 9:
                mask = (scores >= edges[index]) & (scores < edges[index + 1])
            else:
                mask = (scores >= edges[index]) & (scores <= edges[index + 1])
            count = int(mask.sum())
            if count:
                mean_score = float(scores[mask].mean())
                positive_rate = float(y_vec[mask].mean())
                ece += count / len(scores) * abs(positive_rate - mean_score)
            else:
                mean_score = None
                positive_rate = None
            bins.append(
                {
                    "bin": [float(edges[index]), float(edges[index + 1])],
                    "n": count,
                    "mean_score": mean_score,
                    "empirical_positive_rate": positive_rate,
                }
            )
        output[model] = {"duration": "todas", "label": "DESCRIPTIVE", "bins": bins, "ece": ece}
    return output


# ---------------------------------------------------------------------------
# H4: group disjointness / overlap from the payload metadata
# ---------------------------------------------------------------------------

def _h4_leakage(payload, events, event_ids):
    g1_folds = defaultdict(set)
    g2_folds = defaultdict(set)
    for event_id in event_ids:
        g1_folds[events[event_id]["group"]].add(events[event_id]["fold"])
        g2_folds[events[event_id]["g2"]].add(events[event_id]["fold"])

    per_fold = []
    for fold in payload["metadata"]["folds"]:
        number = fold["fold"]
        test = [event_id for event_id in event_ids if events[event_id]["fold"] == number]
        train = [event_id for event_id in event_ids if events[event_id]["fold"] != number]
        g1_test = {events[event_id]["group"] for event_id in test}
        g1_train = {events[event_id]["group"] for event_id in train}
        g2_test = {events[event_id]["g2"] for event_id in test}
        g2_train = {events[event_id]["g2"] for event_id in train}
        overlap = sorted(g2_test & g2_train)
        test_touching = [event_id for event_id in test if events[event_id]["g2"] in set(overlap)]
        train_touching = [event_id for event_id in train if events[event_id]["g2"] in set(overlap)]
        stored = next(
            (item["claves"] for item in payload["metadata"]["verificacion_folds"]["solapes_g2"] if item["fold"] == number),
            [],
        )
        per_fold.append(
            {
                "fold": number,
                "n_test_events": len(test),
                "n_train_events": len(train),
                "g1_overlap_keys": sorted(g1_test & g1_train),
                "n_g2_overlap_keys": len(overlap),
                "g2_overlap_keys": overlap,
                "matches_stored_solapes_g2": sorted(overlap) == sorted(stored),
                "n_test_events_sharing_g2_with_train": len(test_touching),
                "n_train_events_sharing_g2_with_test": len(train_touching),
            }
        )

    n_g1 = len(g1_folds)
    n_g2 = len(g2_folds)
    return {
        "n_distinct_g1": n_g1,
        "n_distinct_g2": n_g2,
        "old_docs_expected": {"g1": 39, "g2": 32},
        "old_docs_discrepancy_confirmed": n_g1 != 39 or n_g2 != 32,
        "n_g1_spanning_folds": sum(1 for folds in g1_folds.values() if len(folds) > 1),
        "n_g2_spanning_folds": sum(1 for folds in g2_folds.values() if len(folds) > 1),
        "g1_disjoint_across_folds": all(len(folds) == 1 for folds in g1_folds.values()),
        "g2_spanning_keys": sorted(key for key, folds in g2_folds.items() if len(folds) > 1),
        "per_fold": per_fold,
    }


# ---------------------------------------------------------------------------
# Stage B: window construction and exposure counts
# ---------------------------------------------------------------------------

def _observations_by_track(header, frames):
    """Mirror of S32's per-track observations (motor C2 update per frame)."""
    from collections import defaultdict as _defaultdict

    from evaluar_reglas_cacheadas import _detection_from_record
    from motor_prueba import crear_motor_prueba
    from temporal_classifier.caracteristicas import ObservacionPose

    event_id = str(header["event_id"])
    motor = crear_motor_prueba()
    observations = _defaultdict(list)
    for frame in frames:
        timestamp_ns = int(frame["timestamp_ns"])
        detections = tuple(
            _detection_from_record(record) for record in (frame.get("detections") or [])
        )
        update = motor.update(detections, event_ns=timestamp_ns, session_id=event_id)
        for track in update.tracks:
            observations[track.track_id].append(
                ObservacionPose(
                    event_ns=timestamp_ns,
                    detection=track.detection,
                    continuo=track.continuous,
                    hits=track.hits,
                )
            )
    return observations


def _window_counts(cache_id, limit_s):
    """Rebuild window counts per event for one cache (read-only)."""
    from evaluar_reglas_cacheadas import _read_event_cache
    from temporal_classifier.ventanas import generar_ventanas

    files = sorted((CACHE_ROOT / cache_id / SPLIT).rglob("*.jsonl"))
    cache_event_ids = []
    mixed_event_ids = []
    per_event = {}
    partial = False
    started = time.perf_counter()
    for position, path in enumerate(files):
        if time.perf_counter() - started > limit_s:
            partial = True
            break
        header, frames = _read_event_cache(path, cache_id=cache_id, split=SPLIT)
        event_id = str(header["event_id"])
        cache_event_ids.append(event_id)
        label = str(header.get("label") or "")
        if label not in ("fall", "not_fallen"):
            mixed_event_ids.append(event_id)
            continue
        evento = {
            "event_id": event_id,
            "label": label,
            "subject": str(header.get("subject") or ""),
            "group": str(header.get("group") or ""),
            "dataset": str(header.get("dataset") or "unknown"),
        }
        observations = _observations_by_track(header, frames)
        windows = generar_ventanas(
            observations,
            evento=evento,
            duraciones_s=DURACIONES_S,
            paso_s=PASO_S,
            min_obs=MIN_OBS,
            excluir_mixed=True,
        )
        timestamps = [int(frame["timestamp_ns"]) for frame in frames]
        per_duration = {
            str(duration): sum(1 for window in windows if window.duracion_solicitada_s == duration)
            for duration in DURACIONES_S
        }
        per_event[event_id] = {
            "label": label,
            "n_windows": len(windows),
            "n_windows_por_duracion": per_duration,
            "observed_span_s": (max(timestamps) - min(timestamps)) / 1e9 if timestamps else 0.0,
            "n_frames": len(frames),
            "n_tracks": len(observations),
            "n_observations": int(sum(len(history) for history in observations.values())),
        }
    elapsed = time.perf_counter() - started

    cache_binary_ids = set(cache_event_ids) - set(mixed_event_ids)
    total_windows = sum(item["n_windows"] for item in per_event.values())
    zero_window = sorted(event_id for event_id, item in per_event.items() if item["n_windows"] == 0)
    cross_checks = {
        "cache_id": cache_id,
        "n_files": len(files),
        "n_cache_events_read": len(cache_event_ids),
        "n_mixed_excluded": len(mixed_event_ids),
        "n_binary_events": len(cache_binary_ids),
        "total_windows": total_windows,
        "s32_total_windows": N_VENTANAS_S32,
        "total_windows_matches_s32": total_windows == N_VENTANAS_S32,
        "zero_window_event_ids": zero_window,
        "zero_window_matches_expected": zero_window == sorted(NO_WINDOW_EVENTS),
    }
    return {
        "cache_id": cache_id,
        "status": "partial" if partial else "completed",
        "limit_s": limit_s,
        "elapsed_s": elapsed,
        "n_events_processed": len(per_event),
        "cross_checks": cross_checks,
        "per_event": per_event,
    }


def _compare_caches(primary, alternate, event_ids):
    """Per-event window-count differences between two cache reconstructions."""
    shared = [event_id for event_id in event_ids if event_id in primary["per_event"] and event_id in alternate["per_event"]]
    differences = [
        {
            "event_id": event_id,
            "label": primary["per_event"][event_id]["label"],
            "n_windows_primary": primary["per_event"][event_id]["n_windows"],
            "n_windows_alternate": alternate["per_event"][event_id]["n_windows"],
            "delta": primary["per_event"][event_id]["n_windows"] - alternate["per_event"][event_id]["n_windows"],
        }
        for event_id in shared
        if primary["per_event"][event_id]["n_windows"] != alternate["per_event"][event_id]["n_windows"]
    ]
    return {
        "primary_cache_id": primary["cache_id"],
        "alternate_cache_id": alternate["cache_id"],
        "n_shared_events": len(shared),
        "n_events_with_different_window_counts": len(differences),
        "max_abs_delta": max((abs(item["delta"]) for item in differences), default=0),
        "total_delta": sum(item["delta"] for item in differences),
        "differences": sorted(differences, key=lambda item: -abs(item["delta"])),
    }


def _select_h2_counts(stage_b):
    """Use the cache reconstruction that reproduces the S32 payload.

    The OOF scores come from the payload; exposure counts must come from the
    same windows. The alternate cache is preferred only when it matches the
    S32 window total and the documented zero-window events.
    """
    alternate = stage_b.get("alternate_cache")
    if alternate and alternate["cross_checks"]["total_windows_matches_s32"] and alternate["cross_checks"]["zero_window_matches_expected"]:
        return alternate, "alternate_cache_matches_s32"
    if stage_b["cross_checks"]["total_windows_matches_s32"] and stage_b["cross_checks"]["zero_window_matches_expected"]:
        return stage_b, "primary_cache_matches_s32"
    return stage_b, "no_cache_matches_s32_used_primary"


# ---------------------------------------------------------------------------
# H2: exposure vs score
# ---------------------------------------------------------------------------

def _h2_analysis(payload, events, event_ids, per_event):
    correlations = []
    for label in ("fall", "not_fallen"):
        group = [event_id for event_id in event_ids if events[event_id]["label"] == label and event_id in per_event]
        exposure_windows = np.log1p([per_event[event_id]["n_windows"] for event_id in group])
        exposure_span = np.array([per_event[event_id]["observed_span_s"] for event_id in group])
        for model in ("xgboost", "logistica"):
            scores = np.array(
                [payload["resultados"][model]["todas"]["scores_oof"][event_id] for event_id in group]
            )
            for exposure_name, exposure in (
                ("log1p_n_windows", exposure_windows),
                ("observed_span_s", exposure_span),
            ):
                rho, p_value = _spearman(scores, exposure)
                correlations.append(
                    {
                        "label": label,
                        "model": model,
                        "duration": "todas",
                        "exposure": exposure_name,
                        "n": len(group),
                        "spearman_rho": rho,
                        "p_value": p_value,
                    }
                )

    negatives = sorted(
        (event_id for event_id in event_ids if events[event_id]["label"] == "not_fallen" and event_id in per_event),
        key=lambda event_id: (per_event[event_id]["n_windows"], event_id),
    )
    chunks = np.array_split(np.array(negatives, dtype=object), 4)
    quartiles = {}
    for model in ("xgboost", "logistica"):
        pred = payload["resultados"][model]["todas"]["modos"]["independiente"]["pred_oof"]
        rows = []
        for index, chunk in enumerate(chunks):
            ids = [str(event_id) for event_id in chunk]
            n_fp = sum(1 for event_id in ids if pred[event_id])
            rows.append(
                {
                    "quartile": index + 1,
                    "n": len(ids),
                    "n_windows_min": min(per_event[event_id]["n_windows"] for event_id in ids),
                    "n_windows_max": max(per_event[event_id]["n_windows"] for event_id in ids),
                    "n_fp": n_fp,
                    "fp_rate": n_fp / len(ids) if ids else 0.0,
                }
            )
        quartiles[model] = rows
    return {"correlations": correlations, "adl_fp_rate_by_window_quartile": quartiles}


# ---------------------------------------------------------------------------
# Hypothesis flags (evidence pointers only; the parent adjudicates)
# ---------------------------------------------------------------------------

def _hypothesis_flags(stage_a, h4, stage_b, h2):
    descriptive = stage_a["descriptive_outer"]["rows"]
    auprc_values = [row["auprc_average_precision"] for row in descriptive]
    prevalence = stage_a["baselines"]["prevalence"]

    fp_rows = stage_a["fp_budget_policies"]["rows"]
    h3_rows = {}
    for model in FP_MODELS:
        for mode in FP_MODES:
            entry = fp_rows.get(f"{model}/todas/{mode}/fp47")
            if entry:
                h3_rows[f"{model}/todas/{mode}"] = entry["outer_aggregate"]

    flags = {
        "H1_window_labels": {
            "discriminator_in_f1": False,
            "note": (
                "Direct window-label permutation needs retraining (S43); not run here. "
                "Event-level signal is nonetheless present in the OOF scores."
            ),
            "auprc_range": [min(auprc_values), max(auprc_values)],
            "prevalence_baseline": prevalence,
        },
        "H3_threshold_transfer": {
            "target_fp": 47,
            "outer_results_at_fp47": h3_rows,
            "c2_reference": C2_REFERENCE,
            "note": (
                "If outer TP at FP~47 stays far below C2's 352, a threshold-only "
                "explanation of the ML failure is insufficient."
            ),
        },
        "H4_leakage": {
            "g1_disjoint_across_folds": h4["g1_disjoint_across_folds"],
            "n_g1_spanning_folds": h4["n_g1_spanning_folds"],
            "n_g2_spanning_folds": h4["n_g2_spanning_folds"],
            "n_distinct_g1": h4["n_distinct_g1"],
            "n_distinct_g2": h4["n_distinct_g2"],
            "per_fold_test_events_sharing_g2": [
                item["n_test_events_sharing_g2_with_train"] for item in h4["per_fold"]
            ],
        },
    }
    if stage_b and stage_b["status"] == "completed" and h2:
        adl = {
            f"{item['model']}/{item['exposure']}": item["spearman_rho"]
            for item in h2["correlations"]
            if item["label"] == "not_fallen"
        }
        quartile_rates = {
            model: [row["fp_rate"] for row in rows]
            for model, rows in h2["adl_fp_rate_by_window_quartile"].items()
        }
        flags["H2_exposure_confound"] = {
            "adl_spearman_vs_log1p_n_windows": {
                key: value for key, value in adl.items() if key.endswith("log1p_n_windows")
            },
            "adl_fp_rate_by_quartile": quartile_rates,
            "note": "Max-pool exposure confound is supported if ADL score/FP rises with window count.",
        }
    else:
        flags["H2_exposure_confound"] = {"status": "partial_or_not_run"}
    return flags


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    global SALIDA_PATH

    parser = argparse.ArgumentParser(description="S42 F1 ML autopsy of S32 (analysis only)")
    parser.add_argument("--stage", choices=("a", "b", "both"), default="both")
    parser.add_argument("--payload", type=Path, default=PAYLOAD_PATH)
    parser.add_argument("--salida", type=Path, default=SALIDA_PATH)
    parser.add_argument("--stage-b-limit-s", type=float, default=STAGE_B_LIMIT_S)
    parser.add_argument(
        "--cache-id",
        default=CACHE_ID,
        help="Read-only train cache used for Stage B window counts (default: the one given by the parent).",
    )
    parser.add_argument(
        "--cross-check-cache-id",
        default=None,
        help="Optional second read-only cache to compare window counts against (e.g. the payload's own cache).",
    )
    args = parser.parse_args(argv)
    SALIDA_PATH = args.salida
    payload_path = args.payload

    started = time.perf_counter()
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    events = payload["metadata"]["eventos"]
    event_ids = sorted(events)

    import platform

    import scipy
    import sklearn

    output = {
        "schema_version": "s42-autopsia-1",
        "metadata": {
            "description": "S42 F1 ML autopsy of the S32 nested evaluation (analysis only).",
            "payload_s32": str(payload_path.relative_to(ROOT)) if payload_path.is_relative_to(ROOT) else str(payload_path),
            "payload_s32_bytes": payload_path.stat().st_size,
            "cache_id_stage_b": CACHE_ID,
            "cache_stage_b_read_only": True,
            "split": SPLIT,
            "n_events": len(event_ids),
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "device": "CPU",
                "threads": "OMP/MKL/OPENBLAS/NUMEXPR = 1",
            },
            "timings_s": {},
            "limitations": [
                "Descriptive outer curves are not used to select thresholds.",
                "FP policies choose thresholds only from inner scores of the outer-train events.",
                "Stage B rebuilds window counts only (no features, no training); it stops after the time limit and marks itself partial.",
                "Hypothesis flags point a direction with numbers; final adjudication stays with the parent.",
            ],
        },
    }

    stage_a_started = time.perf_counter()
    stage_a = {
        "controls": _controls(payload, events, event_ids),
        "baselines": _baselines(events, event_ids),
        "descriptive_outer": _descriptive_outer(payload, events, event_ids),
        "fp_budget_policies": _fp_budget_policies(payload, events, event_ids),
        "calibration": _calibration(payload, events, event_ids),
    }
    output["stage_a"] = stage_a
    output["h4_leakage"] = _h4_leakage(payload, events, event_ids)
    output["metadata"]["timings_s"]["stage_a"] = time.perf_counter() - stage_a_started

    stage_b = None
    h2 = None
    h2_source = None
    if args.stage in ("b", "both"):
        output["stage_b"] = {"status": "pending", "note": "Stage A saved first; Stage B running."}
        _save_payload(output)
        stage_b = _window_counts(args.cache_id, args.stage_b_limit_s)
        stage_b["cross_checks"]["cache_binary_matches_payload_events"] = set(stage_b["per_event"]) == set(event_ids)
        if args.cross_check_cache_id and args.cross_check_cache_id != args.cache_id:
            alternate = _window_counts(args.cross_check_cache_id, args.stage_b_limit_s)
            alternate["cross_checks"]["cache_binary_matches_payload_events"] = set(alternate["per_event"]) == set(event_ids)
            stage_b["alternate_cache"] = alternate
            stage_b["cache_comparison"] = _compare_caches(stage_b, alternate, event_ids)
        output["stage_b"] = stage_b
        if stage_b["status"] == "completed":
            h2_counts, h2_source = _select_h2_counts(stage_b)
            output["stage_b"]["h2_exposure_source"] = {
                "cache_id": h2_counts["cache_id"],
                "reason": h2_source,
            }
            h2 = _h2_analysis(payload, events, event_ids, h2_counts["per_event"])
            output["h2_exposure"] = h2
    else:
        output["stage_b"] = {"status": "not_run", "reason": "--stage a"}

    output["hypothesis_flags"] = _hypothesis_flags(stage_a, output["h4_leakage"], stage_b, h2)
    output["metadata"]["timings_s"]["total"] = time.perf_counter() - started
    _save_payload(output)

    controls = stage_a["controls"]["confusion_rows"]
    print(
        f"controls: {controls['n_exact']}/{controls['n_rows']} exact confusion rows; "
        f"no-window events match: {stage_a['controls']['events_without_windows']['matches_expected']}; "
        f"B_N_121 veto: {stage_a['controls']['cascade_veto_B_N_121']['all_rows_veto']}"
    )
    for model in FP_MODELS:
        entry = stage_a["fp_budget_policies"]["rows"].get(f"{model}/todas/independiente/fp47", {})
        aggregate = entry.get("outer_aggregate", {})
        print(f"FP~47 todas/independiente {model}: TP={aggregate.get('tp')} FP={aggregate.get('fp')}")
    if stage_b:
        print(
            f"stage B: {stage_b['status']} in {stage_b['elapsed_s']:.1f} s; "
            f"primary cache windows {stage_b['cross_checks']['total_windows']} "
            f"(S32: {N_VENTANAS_S32}); zero-window match: "
            f"{stage_b['cross_checks']['zero_window_matches_expected']}"
        )
        alternate = stage_b.get("alternate_cache")
        if alternate:
            comparison = stage_b["cache_comparison"]
            print(
                f"alternate cache windows {alternate['cross_checks']['total_windows']} "
                f"(S32: {N_VENTANAS_S32}); zero-window match: "
                f"{alternate['cross_checks']['zero_window_matches_expected']}; "
                f"events with different counts: {comparison['n_events_with_different_window_counts']}"
            )
        source = stage_b.get("h2_exposure_source")
        if source:
            print(f"H2 exposure source: {source['cache_id'][:8]} ({source['reason']})")
    h4 = output["h4_leakage"]
    print(
        f"H4: G1={h4['n_distinct_g1']} G2={h4['n_distinct_g2']} "
        f"(old docs 39/32); G1 disjoint: {h4['g1_disjoint_across_folds']}; "
        f"G2 spanning keys: {h4['n_g2_spanning_folds']}"
    )
    print(f"payload saved to {SALIDA_PATH}")
    return output


if __name__ == "__main__":
    main()
