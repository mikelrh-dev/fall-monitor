"""Evaluation helpers for annotated synthetic or authorized rule-engine data."""

from dataclasses import dataclass
import math
from typing import Sequence

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.evento_caida import FallEvent


_LABELS = (Posture.STANDING, Posture.SITTING, Posture.LYING)


@dataclass(frozen=True)
class PostureEvaluation:
    confusion: dict[str, dict[str, int]]
    f1_by_class: dict[str, float | None]
    macro_f1: float | None
    coverage: float | None


@dataclass(frozen=True)
class FallReference:
    session_id: str
    event_ns: int

    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id no puede estar vacío")
        if (
            isinstance(self.event_ns, bool)
            or not isinstance(self.event_ns, int)
            or self.event_ns < 0
        ):
            raise ValueError("event_ns debe ser un entero no negativo")


@dataclass(frozen=True)
class FallEventEvaluation:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float | None
    recall: float | None
    false_alarms_per_hour: float | None
    delays_s: tuple[float, ...]


def evaluate_postures(
    expected: Sequence[Posture],
    predicted: Sequence[Posture],
) -> PostureEvaluation:
    """Report class confusion, macro F1 and non-abstained prediction coverage."""
    if len(expected) != len(predicted):
        raise ValueError("Las secuencias de referencia y predicción difieren en longitud")

    labels = (*_LABELS, Posture.UNKNOWN)
    confusion = {
        actual.value: {guess.value: 0 for guess in labels}
        for actual in _LABELS
    }
    for actual, guess in zip(expected, predicted):
        if not isinstance(actual, Posture) or not isinstance(guess, Posture):
            raise ValueError("Las referencias y predicciones deben ser valores Posture")
        if actual is Posture.UNKNOWN:
            raise ValueError("La referencia debe tener postura anotada")
        confusion[actual.value][guess.value] += 1

    f1_by_class: dict[str, float | None] = {}
    for label in _LABELS:
        true_positive = confusion[label.value][label.value]
        actual_count = sum(confusion[label.value].values())
        predicted_count = sum(
            confusion[actual.value][label.value] for actual in _LABELS
        )
        denominator = actual_count + predicted_count
        f1_by_class[label.value] = (
            2.0 * true_positive / denominator if denominator else None
        )

    defined_f1 = [score for score in f1_by_class.values() if score is not None]
    coverage = (
        sum(guess is not Posture.UNKNOWN for guess in predicted) / len(predicted)
        if predicted
        else None
    )
    return PostureEvaluation(
        confusion=confusion,
        f1_by_class=f1_by_class,
        macro_f1=sum(defined_f1) / len(defined_f1) if defined_f1 else None,
        coverage=coverage,
    )


def evaluate_fall_events(
    expected: Sequence[FallReference],
    events: Sequence[FallEvent],
    *,
    negative_exposure_hours: float,
    tolerance_ns: int,
) -> FallEventEvaluation:
    """Greedily match each predicted event once to an earlier same-session label."""
    if (
        isinstance(negative_exposure_hours, bool)
        or not isinstance(negative_exposure_hours, (int, float))
        or not math.isfinite(negative_exposure_hours)
        or negative_exposure_hours < 0.0
    ):
        raise ValueError("negative_exposure_hours debe ser finito y no negativo")
    if isinstance(tolerance_ns, bool) or not isinstance(tolerance_ns, int) or tolerance_ns < 0:
        raise ValueError("tolerance_ns debe ser un entero no negativo")
    if any(not isinstance(reference, FallReference) for reference in expected):
        raise ValueError("expected debe contener FallReference")
    if any(not isinstance(event, FallEvent) for event in events):
        raise ValueError("events debe contener FallEvent")
    if any(
        not event.session_id
        or isinstance(event.event_ns, bool)
        or not isinstance(event.event_ns, int)
        or event.event_ns < 0
        for event in events
    ):
        raise ValueError("Cada evento debe tener sesión y event_ns válido")

    unmatched = list(enumerate(expected))
    delays_s: list[float] = []
    false_positives = 0
    for event in sorted(events, key=lambda item: item.event_ns):
        matches = [
            (index, reference)
            for index, reference in unmatched
            if reference.session_id == event.session_id
            and 0 <= event.event_ns - reference.event_ns <= tolerance_ns
        ]
        if not matches:
            false_positives += 1
            continue
        index, reference = min(
            matches,
            key=lambda pair: event.event_ns - pair[1].event_ns,
        )
        unmatched = [
            pair for pair in unmatched if pair[0] != index
        ]
        delays_s.append((event.event_ns - reference.event_ns) / 1e9)

    true_positives = len(delays_s)
    false_negatives = len(unmatched)
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    return FallEventEvaluation(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=(
            true_positives / precision_denominator
            if precision_denominator
            else None
        ),
        recall=true_positives / recall_denominator if recall_denominator else None,
        false_alarms_per_hour=(
            false_positives / negative_exposure_hours
            if negative_exposure_hours > 0.0
            else None
        ),
        delays_s=tuple(delays_s),
    )
