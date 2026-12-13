"""Reproducible, checksummed prediction-ledger persistence."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence


_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")
PREDICTION_CACHE_SCHEMA_VERSION = 1


def _safe_component(value: Any, field: str) -> str:
    value = str(value)
    if not value or value in (".", "..") or not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError(f"{field} no es un componente de ruta seguro")
    return value


def _json_line(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ) + "\n"


def _serialize_detection(detection: Any) -> dict[str, Any]:
    if isinstance(detection, Mapping):
        bbox = detection.get("bbox_xyxy", detection.get("bbox"))
        confidence = detection.get("confidence")
        keypoints = detection.get("keypoints")
        if bbox is None or confidence is None or keypoints is None:
            raise ValueError("detección serializada incompleta")
        serialized_keypoints = [
            [float(point[0]), float(point[1]), float(point[2])]
            for point in keypoints
        ]
    else:
        bbox = detection.bbox
        confidence = detection.confidence
        serialized_keypoints = [
            [point.x, point.y, point.confidence] for point in detection.keypoints
        ]
    if len(bbox) != 4 or len(serialized_keypoints) != 17:
        raise ValueError("cada detección requiere bbox y 17 keypoints")
    return {
        "bbox_xyxy": [float(value) for value in bbox],
        "confidence": float(confidence),
        "keypoints": serialized_keypoints,
    }


def _read_ledger(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"caché de predicciones vacía: {path}")
    records = [json.loads(line) for line in lines]
    header = records[0]
    if header.get("type") != "header":
        raise ValueError(f"cabecera de caché inválida: {path}")
    frames = [record for record in records[1:] if record.get("type") == "frame"]
    previous_frame_index = -1
    previous_timestamp_ns = -1
    for frame in frames:
        frame_index = frame.get("frame_index")
        timestamp_ns = frame.get("timestamp_ns")
        if (
            isinstance(frame_index, bool)
            or not isinstance(frame_index, int)
            or frame_index < 0
            or isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
            or frame_index <= previous_frame_index
            or timestamp_ns <= previous_timestamp_ns
        ):
            raise ValueError(
                f"índice y timestamp deben ser estrictamente crecientes: {path}"
            )
        previous_frame_index = frame_index
        previous_timestamp_ns = timestamp_ns
    return (
        header,
        frames,
        records[-1].get("type") == "complete",
    )


def write_prediction_event(
    *,
    cache_root: Path,
    cache_id: str,
    event: Mapping[str, Any],
    source_sha256: str,
    settings: Mapping[str, Any],
    frames: Iterable[tuple[int, int, Sequence[Any]]],
) -> dict[str, Any]:
    """Persist every sampled frame, including frames with zero detections."""
    split = event.get("split")
    if split not in ("train", "val"):
        raise ValueError("solo se pueden cachear predicciones train y val")
    if len(source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in source_sha256
    ):
        raise ValueError("source_sha256 debe ser un SHA-256 hexadecimal")
    event_id = _safe_component(event.get("event_id", ""), "event_id")
    dataset = _safe_component(event.get("dataset", ""), "dataset")
    group = _safe_component(event.get("group", ""), "group")
    subject = _safe_component(event.get("subject", ""), "subject")
    cache_id = _safe_component(cache_id, "cache_id")
    event_directory = Path(cache_root) / cache_id / split / dataset / group
    event_directory.mkdir(parents=True, exist_ok=True)
    cache_path = event_directory / f"{event_id}.jsonl"
    partial_path = event_directory / f"{event_id}.jsonl.partial"
    header = {
        "type": "header",
        "schema_version": PREDICTION_CACHE_SCHEMA_VERSION,
        "cache_id": cache_id,
        "source_sha256": source_sha256,
        "settings": dict(settings),
        "event_id": event_id,
        "dataset": dataset,
        "subject": subject,
        "group": group,
        "split": split,
        "label": event.get("label"),
        "source_coverage": event.get("source_coverage"),
    }

    if cache_path.exists():
        existing_header, records, complete = _read_ledger(cache_path)
        if not complete or existing_header != header:
            raise ValueError(f"caché existente no coincide: {cache_path}")
        return {
            "event_id": event_id,
            "frame_count": len(records),
            "reused": True,
        }

    if partial_path.exists():
        existing_header, existing_records, complete = _read_ledger(partial_path)
        if existing_header != header:
            raise ValueError(f"caché parcial no coincide: {partial_path}")
        if complete:
            partial_path.rename(cache_path)
            return {
                "event_id": event_id,
                "frame_count": len(existing_records),
                "reused": True,
            }
    else:
        existing_records = []
        with partial_path.open("x", encoding="utf-8", newline="\n") as ledger:
            ledger.write(_json_line(header))
            ledger.flush()
            os.fsync(ledger.fileno())

    records_by_index: dict[int, dict[str, Any]] = {}
    for record in existing_records:
        frame_index = record["frame_index"]
        if frame_index in records_by_index:
            raise ValueError(f"índice duplicado en caché parcial: {frame_index}")
        records_by_index[frame_index] = record

    last_existing_record = existing_records[-1] if existing_records else None
    previous_input_frame_index = -1
    previous_input_timestamp_ns = -1
    with partial_path.open("a", encoding="utf-8", newline="\n") as ledger:
        for frame_index, timestamp_ns, detections in frames:
            if (
                isinstance(frame_index, bool)
                or not isinstance(frame_index, int)
                or frame_index < 0
                or isinstance(timestamp_ns, bool)
                or not isinstance(timestamp_ns, int)
                or timestamp_ns < 0
            ):
                raise ValueError("índice y timestamp deben ser enteros no negativos")
            if (
                frame_index <= previous_input_frame_index
                or timestamp_ns <= previous_input_timestamp_ns
            ):
                raise ValueError(
                    "índice y timestamp deben ser estrictamente crecientes"
                )
            previous_input_frame_index = frame_index
            previous_input_timestamp_ns = timestamp_ns
            record = {
                "type": "frame",
                "schema_version": PREDICTION_CACHE_SCHEMA_VERSION,
                "event_id": event_id,
                "subject": subject,
                "group": group,
                "split": split,
                "label": event.get("label"),
                "frame_index": frame_index,
                "timestamp_ns": timestamp_ns,
                "detections": [
                    _serialize_detection(detection) for detection in detections
                ],
            }
            previous = records_by_index.get(frame_index)
            if previous is not None:
                if previous != record:
                    raise ValueError(
                        f"predicción cambió al reanudar frame {frame_index}"
                    )
                continue
            if last_existing_record is not None and (
                frame_index <= last_existing_record["frame_index"]
                or timestamp_ns <= last_existing_record["timestamp_ns"]
            ):
                raise ValueError(
                    "índice y timestamp deben continuar estrictamente crecientes "
                    "al reanudar"
                )
            ledger.write(_json_line(record))
            ledger.flush()
            os.fsync(ledger.fileno())
            records_by_index[frame_index] = record
            last_existing_record = record

    if not records_by_index:
        raise ValueError(f"evento sin fotogramas para cachear: {event_id}")
    footer = {"type": "complete", "frame_count": len(records_by_index)}
    with partial_path.open("a", encoding="utf-8", newline="\n") as ledger:
        ledger.write(_json_line(footer))
        ledger.flush()
        os.fsync(ledger.fileno())
    partial_path.rename(cache_path)
    return {
        "event_id": event_id,
        "frame_count": len(records_by_index),
        "reused": False,
    }
