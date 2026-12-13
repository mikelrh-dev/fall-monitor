"""S41-F1b: residual cause classification for the fall-rule replay summaries.

Reads the F1 replay payload (one summary per cache event and profile) and assigns:

- one exclusive primary cause to every false negative (FN: label caida, predicted 0),
- one descriptor to every false positive (FP: label adl, predicted 1),

plus per-profile tables, per-dataset breakdown, discordant event lists between
profiles, TP precursor controls and a bounded recoverable ceiling (""techo"").

This is analysis over an existing payload: it does not re-run the engine, does not
read videos, does not touch val/test/holdout data and never modifies the source
payload. Running it is deterministic: same input payload, same output payload.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

PROFILES = ("c2", "c8gap", "shift20", "trunk20_c8gap")

# Confusion controls fixed before this phase (TP/FP/FN/TN over the 652 binary events).
CONTROL_EXPECTED = {
    "c2": {"tp": 352, "fp": 47, "fn": 41, "tn": 212},
    "c8gap": {"tp": 359, "fp": 52, "fn": 34, "tn": 207},
    "shift20": {"tp": 360, "fp": 52, "fn": 33, "tn": 207},
    "trunk20_c8gap": {"tp": 363, "fp": 57, "fn": 30, "tn": 202},
}
N_EVENTS_PER_PROFILE = 670
N_MIXED_EXPECTED = 18

MARGIN_FIELDS = ("descent", "shoulder_speed", "trunk_rotation", "compression")

# FN taxonomy, fixed in the F1b plan before counting causes. The list order IS the
# exclusive precedence: the first matching rule wins.
FN_CAUSE_PRECEDENCE = (
    "sin_deteccion",
    "sin_candidato_geometria",
    "confirmado_no_primario",
    "pose_no_fiable_dominante",
    "recuperacion_sin_confirmar",
    "tracking_perdido",
    "candidato_en_curso",
    "activacion_sin_curso",
)

# Outcome-dominant classes, in tie-break precedence order. Each class aggregates one
# or more candidate_outcome keys (tracking is the sum of absent + expired tracks).
OUTCOME_CLASSES = (
    ("pose_no_fiable_dominante", ("pose_no_fiable",)),
    ("recuperacion_sin_confirmar", ("recuperacion_observada",)),
    ("tracking_perdido", ("track_ausente", "track_expirado")),
    ("candidato_en_curso", ("candidato_en_curso",)),
)

# Outcomes that drive the fallback rule (activation without course).
ACTIVATION_OUTCOMES = ("activado", "hueco_temporal")

FP_DESCRIPTORS = ("confirmado_con_gap_pose", "confirmado_sin_gap_pose")

LIMITATIONS = (
    "Perspective/context is not observable in these summaries; any such residual stays "
    "inside sin_candidato_geometria as a declared non-observable limit (no invented class).",
    "Geometric margins are computed only over candidates, so sin_candidato_geometria has "
    "no measurable near-miss in this payload.",
    "Mixed-labeled events are counted in sanity but excluded from FN/FP cause tables.",
    "Causes are observational descriptors from replay traces, not proven causal mechanisms; "
    "TP precursor rates are reported to avoid spurious causal claims.",
)


def ratio(numerator: int, denominator: int) -> dict:
    """Exact fraction plus a rounded rate; the fraction is the source of truth."""
    rate = round(numerator / denominator, 6) if denominator else None
    return {"n": numerator, "of": denominator, "rate": rate}


def confusion_counts(records: list[dict]) -> dict:
    """TP/FP/FN/TN over binary events, with mixed events counted separately."""
    counts = Counter({"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0})
    for rec in records:
        if rec["label_binaria"] == "mixed":
            counts["mixed"] += 1
            continue
        truth = rec["label_binaria"] == "caida"
        predicted = rec["predicted"] == 1
        if truth and predicted:
            counts["tp"] += 1
        elif truth:
            counts["fn"] += 1
        elif predicted:
            counts["fp"] += 1
        else:
            counts["tn"] += 1
    return dict(counts)


def classify_fn(rec: dict) -> tuple[str, dict]:
    """Exclusive primary cause for one FN event, following the fixed precedence.

    Tie handling for the outcome-dominant rules (pose > recuperacion > tracking-sum >
    candidato_en_curso):
    - Each class count is the sum of its outcomes (tracking = track_ausente +
      track_expirado), so a single histogram entry is not required to be the maximum.
    - A class is dominant only when its count is the maximum class count AND that
      maximum is at least the global histogram maximum. If activado/hueco_temporal
      strictly exceeds every class, the record falls through to activacion_sin_curso.
    - Ties among classes are broken by the fixed precedence order above (first match
      wins), so the classification is deterministic.
    - An empty histogram with candidates > 0 has no dominant class and is flagged
      explicitly as activacion_sin_curso.
    """
    if rec["n_frames_con_deteccion"] == 0:
        return "sin_deteccion", {}
    if rec["n_candidatos"] == 0:
        return "sin_candidato_geometria", {}
    # Checked before the outcome-dominant rules, regardless of the histogram shape.
    if rec["n_confirmados"] > 0:
        return "confirmado_no_primario", {"n_confirmados": rec["n_confirmados"]}

    histogram = rec["candidate_outcome"] or {}
    class_counts = [
        (name, sum(histogram.get(outcome, 0) for outcome in outcomes))
        for name, outcomes in OUTCOME_CLASSES
    ]
    max_class = max((count for _, count in class_counts), default=0)
    global_max = max(histogram.values(), default=0)
    if max_class > 0 and max_class >= global_max:
        for name, count in class_counts:
            if count == max_class:
                return name, {}
    detail = {}
    if not histogram:
        detail["empty_histogram_with_candidates"] = True
    else:
        dominant = max(histogram, key=lambda k: (histogram[k], k))
        detail["dominant_outcome"] = dominant
        if dominant not in ACTIVATION_OUTCOMES:
            detail["dominant_outcome_not_activation"] = True
    return "activacion_sin_curso", detail


def fp_subevidence(rec: dict) -> dict:
    """Sub-evidence for one FP event: why did the engine confirm an ADL event?"""
    positive_margins = [
        name
        for name in MARGIN_FIELDS
        if (rec["margins"].get(name) or {}).get("min_margin") is not None
        and rec["margins"][name]["min_margin"] > 0
    ]
    return {
        "positive_margins": positive_margins,
        "flags_true_sum": sum(rec["flags_true"].values()),
        "candidate_outcome": rec["candidate_outcome"],
        "predicted_differs_from_any_track": rec["predicted"] != rec["predicted_any_track"],
    }


def classify_profile(records: list[dict]) -> dict:
    """Per-event classification plus the per-profile cause/descriptor tables."""
    fn_counts = Counter({cause: 0 for cause in FN_CAUSE_PRECEDENCE})
    fn_ids = {cause: [] for cause in FN_CAUSE_PRECEDENCE}
    fp_counts = Counter({descriptor: 0 for descriptor in FP_DESCRIPTORS})
    fp_ids = {descriptor: [] for descriptor in FP_DESCRIPTORS}
    events = {}
    edge_cases = {"confirmado_no_primario": [], "empty_histogram_with_candidates": []}
    for rec in records:
        event_id = rec["event_id"]
        if rec["label_binaria"] == "caida" and rec["predicted"] == 0:
            cause, detail = classify_fn(rec)
            fn_counts[cause] += 1
            fn_ids[cause].append(event_id)
            entry = {"outcome": "fn", "cause": cause}
            entry.update(detail)
            events[event_id] = entry
            if cause == "confirmado_no_primario":
                edge_cases["confirmado_no_primario"].append(event_id)
            if detail.get("empty_histogram_with_candidates"):
                edge_cases["empty_histogram_with_candidates"].append(event_id)
        elif rec["label_binaria"] == "adl" and rec["predicted"] == 1:
            descriptor = (
                "confirmado_con_gap_pose"
                if rec["pose_gaps"]["n_gaps"] > 0
                else "confirmado_sin_gap_pose"
            )
            fp_counts[descriptor] += 1
            fp_ids[descriptor].append(event_id)
            entry = {"outcome": "fp", "descriptor": descriptor}
            entry.update(fp_subevidence(rec))
            events[event_id] = entry
    for cause in fn_ids:
        fn_ids[cause].sort()
    for descriptor in fp_ids:
        fp_ids[descriptor].sort()
    return {
        "fn_counts": {cause: fn_counts[cause] for cause in FN_CAUSE_PRECEDENCE},
        "fn_ids": fn_ids,
        "fp_counts": {descriptor: fp_counts[descriptor] for descriptor in FP_DESCRIPTORS},
        "fp_ids": fp_ids,
        "edge_cases": edge_cases,
        "events": events,
    }


def tp_controls(records: list[dict]) -> dict:
    """Precursor prevalence in TP vs FN, to keep causal claims honest."""
    tps = [r for r in records if r["label_binaria"] == "caida" and r["predicted"] == 1]
    fns = [r for r in records if r["label_binaria"] == "caida" and r["predicted"] == 0]
    fns_with_candidates = [r for r in fns if r["n_candidatos"] > 0]

    def rates(group: list[dict]) -> dict:
        return {
            "pose_gap": ratio(sum(1 for r in group if r["pose_gaps"]["n_gaps"] > 0), len(group)),
            "pose_no_fiable": ratio(
                sum(1 for r in group if r["candidate_outcome"].get("pose_no_fiable", 0) > 0),
                len(group),
            ),
            "recuperacion_observada": ratio(
                sum(1 for r in group if r["candidate_outcome"].get("recuperacion_observada", 0) > 0),
                len(group),
            ),
        }

    return {
        "n_tp": len(tps),
        "n_fn": len(fns),
        "tp_rates": rates(tps),
        "fn_rates": rates(fns),
        "fn_with_candidates_rates": rates(fns_with_candidates),
    }


def ceiling(classification: dict, n_fn: int) -> dict:
    """Bounded recoverable ceiling: logic-addressable FN vs detection-bound FN."""
    sin_deteccion = classification["fn_counts"]["sin_deteccion"]
    return {
        "n_fn": n_fn,
        "sin_deteccion_detection_bound": sin_deteccion,
        "logic_addressable_causes_2_to_8": n_fn - sin_deteccion,
        "by_cause": classification["fn_counts"],
        "note": (
            "logic_addressable groups every cause except sin_deteccion (which is bound by "
            "detection, outside the rule engine). Perspective/context residua are not "
            "observable in these summaries and stay inside sin_candidato_geometria."
        ),
    }


def sanity_checks(payload: dict) -> dict:
    """Assert the payload is the expected 4-profile x 670-event replay with exact controls."""
    summaries = payload["resumenes"]
    assert set(summaries) == set(PROFILES), f"unexpected profiles: {sorted(summaries)}"
    controls = payload["controls"]
    event_sets = {}
    report = {}
    for profile in PROFILES:
        records = summaries[profile]
        assert len(records) == N_EVENTS_PER_PROFILE, (
            f"{profile}: expected {N_EVENTS_PER_PROFILE} records, got {len(records)}"
        )
        ids = [rec["event_id"] for rec in records]
        assert len(ids) == len(set(ids)), f"{profile}: duplicate event ids"
        event_sets[profile] = set(ids)
        counts = confusion_counts(records)
        assert counts["mixed"] == N_MIXED_EXPECTED, (
            f"{profile}: expected {N_MIXED_EXPECTED} mixed events, got {counts['mixed']}"
        )
        assert counts["mixed"] + sum(counts[k] for k in ("tp", "fp", "fn", "tn")) == N_EVENTS_PER_PROFILE
        expected = CONTROL_EXPECTED[profile]
        for key, value in expected.items():
            assert counts[key] == value, f"{profile}: {key} expected {value}, got {counts[key]}"
            assert controls[profile]["expected"][key] == value, (
                f"{profile}: stored expected {key} mismatch ({controls[profile]['expected'][key]} != {value})"
            )
            assert controls[profile]["obtained"][key] == value, (
                f"{profile}: stored obtained {key} mismatch ({controls[profile]['obtained'][key]} != {value})"
            )
        assert controls[profile]["expected"]["mixed"] == N_MIXED_EXPECTED
        assert controls[profile]["obtained"]["mixed"] == counts["mixed"]
        assert controls[profile]["ok"] is True, f"{profile}: stored control is not OK"
        report[profile] = {
            "n_events": len(records),
            "n_binary": N_EVENTS_PER_PROFILE - counts["mixed"],
            "n_mixed": counts["mixed"],
            "confusion": {k: counts[k] for k in ("tp", "fp", "fn", "tn")},
            "control_expected": expected,
            "control_ok": True,
        }
    # Same cache events replayed under every profile, so events are pairwise comparable.
    assert all(ids == event_sets["c2"] for ids in event_sets.values()), "profiles replay different events"
    report["all_controls_ok"] = True
    return report


def dataset_breakdown(records: list[dict], classification: dict) -> dict:
    """FN cause counts per dataset for one profile (used for trunk20)."""
    datasets = {}
    cause_by_id = {
        event_id: entry["cause"]
        for event_id, entry in classification["events"].items()
        if entry["outcome"] == "fn"
    }
    for rec in records:
        if rec["event_id"] not in cause_by_id:
            continue
        entry = datasets.setdefault(rec["dataset"], Counter({cause: 0 for cause in FN_CAUSE_PRECEDENCE}))
        entry[cause_by_id[rec["event_id"]]] += 1
    return {
        dataset: {
            "fn_total": sum(counts.values()),
            "causes": {cause: counts[cause] for cause in FN_CAUSE_PRECEDENCE},
        }
        for dataset, counts in sorted(datasets.items())
    }


def discordances(
    records_by_profile: dict[str, dict[str, dict]],
    classifications: dict[str, dict],
    target: str,
) -> dict:
    """C2 -> target event flips on caida events: FN->TP (recovered) and TP->FN (lost)."""

    def outcome(rec: dict) -> str:
        if rec["label_binaria"] != "caida":
            return "not_caida"
        return "tp" if rec["predicted"] == 1 else "fn"

    def fn_cause_by_id(profile: str) -> dict:
        return {
            event_id: entry["cause"]
            for event_id, entry in classifications[profile]["events"].items()
            if entry["outcome"] == "fn"
        }

    cause_c2 = fn_cause_by_id("c2")
    cause_target = fn_cause_by_id(target)
    recovered, lost = [], []
    for event_id in sorted(records_by_profile["c2"]):
        c2_rec = records_by_profile["c2"][event_id]
        target_rec = records_by_profile[target][event_id]
        c2_out, target_out = outcome(c2_rec), outcome(target_rec)
        if c2_out == "fn" and target_out == "tp":
            recovered.append({"event_id": event_id, "c2_cause": cause_c2[event_id]})
        elif c2_out == "tp" and target_out == "fn":
            lost.append({"event_id": event_id, "target_cause": cause_target[event_id]})
    return {
        "recovered_fn_to_tp": recovered,
        "lost_tp_to_fn": lost,
        "n_recovered": len(recovered),
        "n_lost": len(lost),
    }


def build_payload(source: dict) -> dict:
    sanity = sanity_checks(source)
    summaries = source["resumenes"]
    records_by_profile = {p: {r["event_id"]: r for r in summaries[p]} for p in PROFILES}
    classifications = {p: classify_profile(summaries[p]) for p in PROFILES}
    return {
        "metadata": {
            "phase": "S41-F1b",
            "description": "Residual FN/FP cause classification, TP controls and bounded recoverable ceiling",
            "source_payload": "experiments/s41/salidas/replay_resumenes_s41.json",
            "n_events_per_profile": N_EVENTS_PER_PROFILE,
            "n_mixed_per_profile": N_MIXED_EXPECTED,
            "fn_cause_precedence_exclusive": list(FN_CAUSE_PRECEDENCE),
            "fn_outcome_class_tie_break_order": [name for name, _ in OUTCOME_CLASSES],
            "taxonomy_verbatim": {
                "fn_precedence": [
                    "1 sin_deteccion: n_frames_con_deteccion==0",
                    "2 sin_candidato_geometria: n_candidatos==0",
                    "3 confirmados>0 (with predicted=0) -> confirmado_no_primario (check this BEFORE outcome-dominant rules if n_confirmados>0, regardless of histogram)",
                    "4 pose_no_fiable_dominante: n_confirmados==0 and pose_no_fiable is the maximum outcome count (ties broken by this precedence order)",
                    "5 recuperacion_sin_confirmar: n_confirmados==0 and recuperacion_observada maximum",
                    "6 tracking_perdido: n_confirmados==0 and (track_ausente+track_expirado) maximum",
                    "7 candidato_en_curso: n_confirmados==0 and candidato_en_curso maximum",
                    "8 activacion_sin_curso: otherwise (activado/hueco_temporal dominant or empty histogram with candidates>0 - flag such records explicitly in a subfield)",
                ],
                "precedence_note": "precedence between 4-7: evaluate outcome maxima in that order (pose > recuperacion > tracking-sum > candidato_en_curso). Document tie handling in code.",
                "fp_descriptor": "confirmado_con_gap_pose if pose_gaps.n_gaps>0 else confirmado_sin_gap_pose",
            },
            "fn_taxonomy_definition": {
                "sin_deteccion": "n_frames_con_deteccion == 0",
                "sin_candidato_geometria": "n_candidatos == 0 with detection > 0 (perspective/context residua non-observable here)",
                "confirmado_no_primario": "n_confirmados > 0 with predicted == 0 (checked before outcome-dominant rules)",
                "pose_no_fiable_dominante": "n_confirmados == 0 and pose_no_fiable is the maximum outcome class",
                "recuperacion_sin_confirmar": "n_confirmados == 0 and recuperacion_observada is the maximum outcome class",
                "tracking_perdido": "n_confirmados == 0 and (track_ausente + track_expirado) is the maximum outcome class",
                "candidato_en_curso": "n_confirmados == 0 and candidato_en_curso is the maximum outcome class",
                "activacion_sin_curso": "otherwise: activado/hueco_temporal dominant, or empty histogram with candidates > 0 (flagged)",
            },
            "fp_descriptor_definition": {
                "confirmado_con_gap_pose": "label adl, predicted 1, pose_gaps.n_gaps > 0",
                "confirmado_sin_gap_pose": "label adl, predicted 1, pose_gaps.n_gaps == 0",
            },
            "tie_handling": (
                "Outcome classes are compared by summed counts; a class is dominant when it "
                "reaches both the maximum class count and at least the global histogram maximum; "
                "ties are broken by pose > recuperacion > tracking-sum > candidato_en_curso."
            ),
            "limitations": list(LIMITATIONS),
        },
        "sanity": sanity,
        "fn_causes": {
            "per_profile": {
                p: {
                    "n_fn": sum(classifications[p]["fn_counts"].values()),
                    "counts": classifications[p]["fn_counts"],
                    "ids": classifications[p]["fn_ids"],
                }
                for p in PROFILES
            }
        },
        "fp_descriptors": {
            "per_profile": {
                p: {
                    "n_fp": sum(classifications[p]["fp_counts"].values()),
                    "counts": classifications[p]["fp_counts"],
                    "ids": classifications[p]["fp_ids"],
                }
                for p in PROFILES
            }
        },
        "per_dataset": {
            "trunk20_c8gap_fn_causes": dataset_breakdown(
                summaries["trunk20_c8gap"], classifications["trunk20_c8gap"]
            )
        },
        "discordances": {
            "c2_to_trunk20": discordances(records_by_profile, classifications, "trunk20_c8gap"),
            "c2_to_shift20": discordances(records_by_profile, classifications, "shift20"),
        },
        "tp_controls": {p: tp_controls(summaries[p]) for p in PROFILES},
        "ceiling": {
            p: ceiling(classifications[p], sanity[p]["confusion"]["fn"]) for p in PROFILES
        },
        "edge_cases": {p: classifications[p]["edge_cases"] for p in PROFILES},
        "events": {p: classifications[p]["events"] for p in PROFILES},
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "experiments" / "s41" / "salidas" / "replay_resumenes_s41.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "experiments" / "s41" / "salidas" / "clasificacion_s41.json",
    )
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    payload = build_payload(source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
