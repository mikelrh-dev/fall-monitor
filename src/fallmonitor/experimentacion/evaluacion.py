"""Métricas por evento para clips con etiquetas de evento (no etiquetas de postura por fotograma)."""

from __future__ import annotations

from typing import Iterable


def event_level_metrics(
    outcomes: Iterable[tuple[str, bool]],
) -> dict[str, int | float | None]:
    """Calcula métricas por evento desde pares etiqueta/predicción."""
    tp = fp = tn = fn = excluded_mixed = 0
    for label, predicted_fall in outcomes:
        if label == "mixed":
            excluded_mixed += 1
        elif label == "fall":
            if predicted_fall:
                tp += 1
            else:
                fn += 1
        elif label == "not_fallen":
            if predicted_fall:
                fp += 1
            else:
                tn += 1
        else:
            raise ValueError(f"etiqueta de evento no reconocida: {label!r}")

    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else None
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "excluded_mixed": excluded_mixed,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "scored_events": tp + fp + tn + fn,
    }
