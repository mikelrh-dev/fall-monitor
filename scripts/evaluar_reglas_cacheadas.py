"""Compara ablaciones de reglas sobre predicciones cacheadas sin ejecutar YOLO."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fallmonitor.contracts import Detection, Keypoint  # noqa: E402
from fallmonitor.experimentacion.evaluacion import event_level_metrics  # noqa: E402
from fallmonitor.reglas.clasificador_postura import Posture  # noqa: E402
from fallmonitor.reglas.configuracion import (  # noqa: E402
    ShadowRuleSettings,
    shadow_rule_settings_from_mapping,
)
from fallmonitor.reglas.motor_simple import SimpleRuleEngine  # noqa: E402
from fallmonitor.reglas.tipos_evento import FallStatus  # noqa: E402


DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "keypoints_l1280_split_v4.csv"
DEFAULT_CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
DEFAULT_TEMPORAL_DATASET_ROOT = ROOT / "artifacts" / "temporal_dataset"


def _expected_event_ids(manifest_path: Path, split: str) -> set[str]:
    with manifest_path.open(encoding="utf-8-sig", newline="") as source:
        return {
            row["event_id"]
            for row in csv.DictReader(source)
            if row.get("split") == split
        }


def _expected_event_ids_for_cache(
    *,
    manifest_path: Path,
    split: str,
    cache_settings: dict[str, Any],
    temporal_dataset_root: Path,
) -> set[str]:
    expected = _expected_event_ids(manifest_path, split)
    if cache_settings.get("input_mode") != "extracted-images":
        return expected
    temporal_dataset_id = cache_settings.get("temporal_dataset_id")
    if not temporal_dataset_id:
        raise ValueError("la caché extraída no identifica temporal_dataset_id")
    dataset_manifest_path = (
        temporal_dataset_root / temporal_dataset_id / "dataset_manifest.json"
    )
    document = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != 1
        or document.get("dataset_id") != temporal_dataset_id
        or document.get("dataset_kind") != "full"
    ):
        raise ValueError(
            f"la caché no usa un dataset temporal completo: {dataset_manifest_path}"
        )
    all_included = {
        event["event_id"]
        for event in document.get("included_events", [])
    }
    excluded = {
        event["event_id"]: event.get("reason")
        for event in document.get("exclusions", [])
    }
    if any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values()):
        raise ValueError(f"exclusión sin motivo en {dataset_manifest_path}")
    if all_included & set(excluded):
        raise ValueError(f"evento incluido y excluido en {dataset_manifest_path}")
    authorized = _expected_event_ids(manifest_path, "train") | _expected_event_ids(
        manifest_path, "val"
    )
    if all_included | set(excluded) != authorized:
        raise ValueError(
            f"el manifiesto temporal no cubre exactamente train/val: "
            f"{dataset_manifest_path}"
        )
    included = {
        event["event_id"]
        for event in document.get("included_events", [])
        if event.get("split") == split
    }
    return expected & included


def _load_variants(path: Path) -> list[tuple[str, ShadowRuleSettings]]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1 or not isinstance(config.get("variants"), list):
        raise ValueError(f"configuración de ablaciones inválida: {path}")
    variants = []
    seen = set()
    for variant in config["variants"]:
        if not isinstance(variant, dict):
            raise ValueError("cada variante debe ser un objeto")
        name = variant.get("name")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"nombre de variante ausente o duplicado: {name!r}")
        seen.add(name)
        settings_payload = {
            key: value for key, value in variant.items() if key != "name"
        }
        variants.append(
            (name, shadow_rule_settings_from_mapping(settings_payload))
        )
    return variants


def _detection_from_record(record: dict[str, Any]) -> Detection:
    return Detection(
        bbox=tuple(record["bbox_xyxy"]),
        confidence=record["confidence"],
        keypoints=tuple(
            Keypoint(x=point[0], y=point[1], confidence=point[2])
            for point in record["keypoints"]
        ),
    )


def _read_event_cache(path: Path, *, cache_id: str, split: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 3:
        raise ValueError(f"caché de evento incompleta: {path}")
    decoded = [json.loads(line) for line in lines]
    header = decoded[0]
    footer = decoded[-1]
    if (
        header.get("type") != "header"
        or header.get("cache_id") != cache_id
        or header.get("split") != split
        or footer.get("type") != "complete"
    ):
        raise ValueError(f"cabecera o cierre inválido: {path}")
    frames = [record for record in decoded[1:-1] if record.get("type") == "frame"]
    if footer.get("frame_count") != len(frames):
        raise ValueError(f"conteo de frames no coincide: {path}")
    if any(record.get("split") != split for record in frames):
        raise ValueError(f"split de frame no coincide: {path}")
    return header, frames


def _evaluate_variant(
    files: list[Path],
    *,
    cache_id: str,
    split: str,
    settings: ShadowRuleSettings,
    include_failure_analysis: bool = False,
) -> dict[str, Any]:
    outcomes = []
    total_frames = 0
    tracked_frames = 0
    raw_unknown_frames = 0
    abstained_frames = 0
    lying_frames = 0
    false_negative_events = []
    false_positive_events = []
    dataset_stats: dict[str, dict[str, Any]] = {}
    for path in files:
        header, frames = _read_event_cache(path, cache_id=cache_id, split=split)
        dataset = str(header.get("dataset") or "unknown")
        dataset_result = dataset_stats.setdefault(
            dataset,
            {
                "outcomes": [],
                "events": 0,
                "frames": 0,
                "tracked_frames": 0,
                "raw_unknown_frames": 0,
                "abstained_frames": 0,
                "lying_frames": 0,
            },
        )
        engine = SimpleRuleEngine(settings=settings)
        predicted_fall = False
        previous_timestamp = -1
        fall_status_counts: Counter[str] = Counter()
        fall_reason_counts: Counter[str] = Counter()
        raw_posture_counts: Counter[str] = Counter()
        tracking_reason_counts: Counter[str] = Counter()
        candidate_observed = False
        transition_trace = []
        previous_trace_state = None
        dataset_result["events"] += 1
        for frame in frames:
            timestamp_ns = frame["timestamp_ns"]
            if timestamp_ns <= previous_timestamp:
                raise ValueError(f"timestamps no monótonos en {path}")
            previous_timestamp = timestamp_ns
            detections = tuple(
                _detection_from_record(record)
                for record in frame["detections"]
            )
            update = engine.update(
                detections,
                event_ns=timestamp_ns,
                session_id=header["event_id"],
            )
            fall_status = update.fall.status.value
            fall_status_counts[fall_status] += 1
            if update.fall.reason is not None:
                fall_reason_counts[update.fall.reason] += 1
            candidate_observed = (
                candidate_observed or update.fall.status is FallStatus.CANDIDATE
            )
            if include_failure_analysis:
                raw_posture = (
                    update.raw_posture.posture.value
                    if update.raw_posture is not None
                    else None
                )
                raw_posture_counts[raw_posture or "ABSTAINED"] += 1
                if update.tracking.reason is not None:
                    tracking_reason_counts[update.tracking.reason] += 1
                trace_state = (
                    raw_posture,
                    fall_status,
                    update.fall.reason,
                    update.tracking.reason,
                    update.tracking.continuous,
                )
                if trace_state != previous_trace_state:
                    transition_trace.append(
                        {
                            "timestamp_ns": timestamp_ns,
                            "raw_posture": raw_posture,
                            "fall_status": fall_status,
                            "fall_reason": update.fall.reason,
                            "tracking_reason": update.tracking.reason,
                            "tracking_continuous": update.tracking.continuous,
                        }
                    )
                    previous_trace_state = trace_state
            total_frames += 1
            dataset_result["frames"] += 1
            if update.raw_posture is None:
                abstained_frames += 1
                dataset_result["abstained_frames"] += 1
            else:
                tracked_frames += 1
                dataset_result["tracked_frames"] += 1
                if update.raw_posture.posture is Posture.UNKNOWN:
                    raw_unknown_frames += 1
                    dataset_result["raw_unknown_frames"] += 1
                if update.raw_posture.posture is Posture.LYING:
                    lying_frames += 1
                    dataset_result["lying_frames"] += 1
            if update.fall.event is not None:
                predicted_fall = True
        # Cierre de secuencia: un stream continuo emitiría los eventos
        # retenidos por el veto de sentado al vencer su ventana; sin
        # este flush, los clips que terminan dentro de la ventana los
        # censurarían como falsos negativos.
        for flushed in engine.flush_sitting_veto():
            if flushed.fall.event is not None:
                predicted_fall = True
        outcome = (header.get("label", ""), predicted_fall)
        outcomes.append(outcome)
        dataset_result["outcomes"].append(outcome)
        if include_failure_analysis:
            event_metrics = event_level_metrics([outcome])
            if event_metrics["fn"] or event_metrics["fp"]:
                diagnostic = {
                    "event_id": header["event_id"],
                    "dataset": dataset,
                    "label": outcome[0],
                    "predicted_fall": predicted_fall,
                    "candidate_observed": candidate_observed,
                    "fall_status_counts": dict(sorted(fall_status_counts.items())),
                    "fall_reason_counts": dict(sorted(fall_reason_counts.items())),
                    "raw_posture_counts": dict(sorted(raw_posture_counts.items())),
                    "tracking_reason_counts": dict(
                        sorted(tracking_reason_counts.items())
                    ),
                    "transition_trace": transition_trace,
                }
                if event_metrics["fn"]:
                    false_negative_events.append(diagnostic)
                if event_metrics["fp"]:
                    false_positive_events.append(diagnostic)

    by_dataset = {}
    for dataset, counts in sorted(dataset_stats.items()):
        dataset_outcomes = counts.pop("outcomes")
        dataset_tracked_frames = counts["tracked_frames"]
        by_dataset[dataset] = {
            **event_level_metrics(dataset_outcomes),
            **counts,
            "raw_unknown_rate_on_tracked": (
                counts["raw_unknown_frames"] / dataset_tracked_frames
                if dataset_tracked_frames
                else None
            ),
            "tracked_frame_rate": (
                dataset_tracked_frames / counts["frames"] if counts["frames"] else None
            ),
        }

    result = {
        **event_level_metrics(outcomes),
        "events": len(files),
        "frames": total_frames,
        "tracked_frames": tracked_frames,
        "raw_unknown_frames": raw_unknown_frames,
        "abstained_frames": abstained_frames,
        "lying_frames": lying_frames,
        "raw_unknown_rate_on_tracked": (
            raw_unknown_frames / tracked_frames if tracked_frames else None
        ),
        "tracked_frame_rate": tracked_frames / total_frames if total_frames else None,
        "by_dataset": by_dataset,
    }
    if include_failure_analysis:
        result["false_negative_events"] = false_negative_events
        result["false_positive_events"] = false_positive_events
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa ablaciones del motor sobre una caché fija de predicciones "
            "YOLO; no carga el modelo ni ajusta con val."
        )
    )
    parser.add_argument("--mode", choices=("calibrate", "evaluate"), required=True)
    parser.add_argument("--cache-id", required=True)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument(
        "--temporal-dataset-root",
        type=Path,
        default=DEFAULT_TEMPORAL_DATASET_ROOT,
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--variants", type=Path, default=None)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--failure-analysis-output",
        type=Path,
        help=(
            "escribe un JSON por evento con estados y motivos de cada falso "
            "negativo; solo está permitido en modo calibrate (train)"
        ),
    )
    args = parser.parse_args(argv)

    if args.variants is None:
        parser.error("--variants es obligatorio: indica el JSON de variantes")

    if args.failure_analysis_output and args.mode != "calibrate":
        parser.error("--failure-analysis-output solo está permitido en modo calibrate")

    split = "train" if args.mode == "calibrate" else "val"
    try:
        split_directory = args.cache_root / args.cache_id / split
        files = sorted(split_directory.rglob("*.jsonl"))
        actual = set()
        headers = []
        for path in files:
            header, _ = _read_event_cache(path, cache_id=args.cache_id, split=split)
            event_id = header["event_id"]
            if event_id in actual:
                raise ValueError(f"evento duplicado en caché: {event_id}")
            actual.add(event_id)
            headers.append(header)
        cache_settings = headers[0].get("settings", {}) if headers else {}
        expected = _expected_event_ids_for_cache(
            manifest_path=args.manifest,
            split=split,
            cache_settings=cache_settings,
            temporal_dataset_root=args.temporal_dataset_root,
        )
        missing = expected - actual
        unexpected = actual - expected
        if missing or unexpected:
            raise ValueError(
                f"cobertura incompleta: faltan {len(missing)}; "
                f"sobran {len(unexpected)} eventos"
            )
        variants = _load_variants(args.variants)
        results = {
            name: _evaluate_variant(
                files,
                cache_id=args.cache_id,
                split=split,
                settings=settings,
                include_failure_analysis=bool(args.failure_analysis_output),
            )
            for name, settings in variants
        }
        report = {
            "mode": args.mode,
            "split": split,
            "cache_id": args.cache_id,
            "weights_sha256": headers[0]["settings"]["weights_sha256"] if headers else None,
            "events": len(files),
            "variants": results,
            "interpretation_note": (
                "Las etiquetas son por evento: no se calcula exactitud de postura "
                "por fotograma. Las variantes se comparan sobre predicciones "
                "idénticas; no se selecciona automáticamente un ganador."
            ),
        }
        serialized = json.dumps(report, ensure_ascii=False, indent=2)
        if args.output:
            args.output.write_text(serialized + "\n", encoding="utf-8")
        if args.failure_analysis_output:
            failure_analysis = {
                "mode": args.mode,
                "split": split,
                "cache_id": args.cache_id,
                "weights_sha256": report["weights_sha256"],
                "variants": {
                    name: result["false_negative_events"]
                    for name, result in results.items()
                },
                "false_positive_events": {
                    name: result["false_positive_events"]
                    for name, result in results.items()
                },
            }
            args.failure_analysis_output.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            args.failure_analysis_output.write_text(
                json.dumps(failure_analysis, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        print(serialized)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
