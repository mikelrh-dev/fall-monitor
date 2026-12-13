"""Reproducible, resumable extraction of timestamped temporal datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping

from fallmonitor.experimentacion.predicciones import sampled_frames


TEMPORAL_DATASET_SCHEMA_VERSION = 1
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")


@dataclass(frozen=True)
class TemporalDatasetSettings:
    sample_fps: float = 8.0
    jpeg_quality: int = 95
    max_frames_per_event: int | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.sample_fps) or self.sample_fps <= 0:
            raise ValueError("sample_fps debe ser finito y positivo")
        if (
            isinstance(self.jpeg_quality, bool)
            or not isinstance(self.jpeg_quality, int)
            or not 1 <= self.jpeg_quality <= 100
        ):
            raise ValueError("jpeg_quality debe estar entre 1 y 100")
        if self.max_frames_per_event is not None and (
            isinstance(self.max_frames_per_event, bool)
            or not isinstance(self.max_frames_per_event, int)
            or self.max_frames_per_event <= 0
        ):
            raise ValueError("max_frames_per_event debe ser un entero positivo")


def temporal_dataset_id(
    *,
    events_sha256: str,
    settings: TemporalDatasetSettings,
    exclusions: Iterable[Mapping[str, Any]] = (),
) -> str:
    payload = {
        "schema_version": TEMPORAL_DATASET_SCHEMA_VERSION,
        "events_sha256": events_sha256,
        "settings": asdict(settings),
        "exclusions": sorted(
            (dict(exclusion) for exclusion in exclusions),
            key=lambda exclusion: exclusion["event_id"],
        ),
        "image_format": "jpg",
        "preserve_source_dimensions": True,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def write_temporal_dataset_manifest(
    *,
    output_root: Path,
    dataset_id: str,
    settings: TemporalDatasetSettings,
    events: Iterable[Mapping[str, Any]],
    exclusions: Iterable[Mapping[str, Any]] = (),
    dataset_kind: str,
) -> Path:
    if dataset_kind not in ("full", "pilot"):
        raise ValueError("dataset_kind debe ser full o pilot")
    dataset_id = _safe_path_component(dataset_id, "dataset_id")
    included_events = []
    seen_event_ids: set[str] = set()
    for event in events:
        event_id = _safe_path_component(event.get("event_id", ""), "event_id")
        if event_id in seen_event_ids:
            raise ValueError(f"evento duplicado en dataset: {event_id}")
        if event.get("split") not in ("train", "val"):
            raise ValueError("solo se pueden incluir eventos train y val")
        seen_event_ids.add(event_id)
        included_events.append(
            {
                field: event.get(field)
                for field in (
                    "event_id",
                    "dataset",
                    "subject",
                    "group",
                    "split",
                    "label",
                )
            }
        )
    exclusion_records = []
    seen_exclusion_ids: set[str] = set()
    for exclusion in exclusions:
        event_id = _safe_path_component(
            exclusion.get("event_id", ""), "excluded_event_id"
        )
        reason = exclusion.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"la exclusión {event_id} requiere un motivo")
        if event_id in seen_exclusion_ids or event_id in seen_event_ids:
            raise ValueError(f"exclusión duplicada o incluida: {event_id}")
        seen_exclusion_ids.add(event_id)
        exclusion_records.append(
            {"event_id": event_id, "reason": reason.strip()}
        )
    document = {
        "schema_version": TEMPORAL_DATASET_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "dataset_kind": dataset_kind,
        "settings": asdict(settings),
        "included_events": included_events,
        "exclusions": sorted(exclusion_records, key=lambda item: item["event_id"]),
    }
    serialized = json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ) + "\n"
    dataset_directory = Path(output_root) / dataset_id
    dataset_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_directory / "dataset_manifest.json"
    partial_path = dataset_directory / "dataset_manifest.json.partial"
    if manifest_path.exists():
        if manifest_path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"el manifiesto de dataset existente no coincide: {manifest_path}")
        return manifest_path
    if partial_path.exists():
        if partial_path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"manifiesto parcial de dataset no coincide: {partial_path}")
    else:
        with partial_path.open("x", encoding="utf-8", newline="\n") as manifest:
            manifest.write(serialized)
            manifest.flush()
            os.fsync(manifest.fileno())
    partial_path.rename(manifest_path)
    return manifest_path


def _safe_path_component(value: Any, field: str) -> str:
    value = str(value)
    if not value or value in (".", "..") or not _SAFE_COMPONENT.fullmatch(value):
        raise ValueError(f"{field} no es un componente de ruta seguro")
    return value


def _json_line(value: Mapping[str, Any]) -> str:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ) + "\n"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _read_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"manifiesto de evento vacío: {path}")
    decoded = [json.loads(line) for line in lines]
    header = decoded[0]
    if header.get("type") != "header":
        raise ValueError(f"cabecera de manifiesto inválida: {path}")
    complete = decoded[-1].get("type") == "complete"
    records = [
        item for item in decoded[1:] if item.get("type") == "frame"
    ]
    return header, records, complete


def _verify_frame_files(event_directory: Path, records: Iterable[Mapping[str, Any]]) -> None:
    for record in records:
        image_path = event_directory / str(record["image"])
        if not image_path.is_file():
            raise ValueError(f"falta una imagen del dataset temporal: {image_path}")
        if _sha256_bytes(image_path.read_bytes()) != record["image_sha256"]:
            raise ValueError(f"checksum de imagen incorrecto: {image_path}")


def write_event_dataset(
    *,
    output_root: Path,
    dataset_id: str,
    event: Mapping[str, Any],
    frames: Iterable[tuple[int, int, Any]],
    source_sha256: str,
    settings: TemporalDatasetSettings,
    encode_jpeg: Callable[[Any, int], bytes],
) -> dict[str, Any]:
    """Write one event's selected frames and a verified JSONL resume ledger."""
    if event.get("split") not in ("train", "val"):
        raise ValueError("solo se pueden extraer eventos train y val")
    if len(source_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in source_sha256
    ):
        raise ValueError("source_sha256 debe ser un SHA-256 hexadecimal")
    event_id = _safe_path_component(event.get("event_id", ""), "event_id")
    dataset = _safe_path_component(event.get("dataset", ""), "dataset")
    group = _safe_path_component(event.get("group", ""), "group")
    subject = _safe_path_component(event.get("subject", ""), "subject")
    split = str(event["split"])

    event_directory = (
        Path(output_root)
        / _safe_path_component(dataset_id, "dataset_id")
        / split
        / dataset
        / group
        / event_id
    )
    event_directory.mkdir(parents=True, exist_ok=True)
    manifest_path = event_directory / "manifest.jsonl"
    partial_path = event_directory / "manifest.jsonl.partial"
    header = {
        "type": "header",
        "schema_version": TEMPORAL_DATASET_SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "settings": asdict(settings),
        "source_sha256": source_sha256,
        "event_id": event_id,
        "dataset": dataset,
        "subject": subject,
        "group": group,
        "split": split,
        "label": event.get("label"),
        "source_coverage": event.get("source_coverage"),
    }

    if manifest_path.exists():
        existing_header, records, complete = _read_manifest(manifest_path)
        if not complete or existing_header != header:
            raise ValueError(f"el manifiesto existente no coincide: {manifest_path}")
        _verify_frame_files(event_directory, records)
        footer = json.loads(manifest_path.read_text(encoding="utf-8").splitlines()[-1])
        return {
            "event_id": event_id,
            "frame_count": footer["frame_count"],
            "image_bytes": footer["image_bytes"],
            "reused": True,
        }

    if partial_path.exists():
        existing_header, existing_records, complete = _read_manifest(partial_path)
        if existing_header != header:
            raise ValueError(f"el manifiesto parcial no coincide: {partial_path}")
        if complete:
            _verify_frame_files(event_directory, existing_records)
            footer = json.loads(
                partial_path.read_text(encoding="utf-8").splitlines()[-1]
            )
            if (
                footer.get("frame_count") != len(existing_records)
                or footer.get("image_bytes")
                != sum(int(record["image_bytes"]) for record in existing_records)
            ):
                raise ValueError(f"cierre parcial inválido: {partial_path}")
            partial_path.rename(manifest_path)
            return {
                "event_id": event_id,
                "frame_count": footer["frame_count"],
                "image_bytes": footer["image_bytes"],
                "reused": True,
            }
    else:
        existing_records = []
        with partial_path.open("x", encoding="utf-8", newline="\n") as ledger:
            ledger.write(_json_line(header))
            ledger.flush()
            os.fsync(ledger.fileno())

    previous_by_index: dict[int, dict[str, Any]] = {}
    for record in existing_records:
        source_index = record["source_frame_index"]
        if source_index in previous_by_index:
            raise ValueError(f"índice duplicado en manifiesto parcial: {source_index}")
        previous_by_index[source_index] = record
    existing_indices = set(previous_by_index)
    observed_existing_indices: set[int] = set()

    frame_count = len(existing_records)
    image_bytes = sum(int(record["image_bytes"]) for record in existing_records)
    selected_count = 0
    with partial_path.open("a", encoding="utf-8", newline="\n") as ledger:
        sampled = sampled_frames(frames, sample_fps=settings.sample_fps)
        if settings.max_frames_per_event is not None:
            sampled = itertools.islice(sampled, settings.max_frames_per_event)
        for source_frame_index, timestamp_ns, frame in sampled:
            selected_count += 1
            encoded = encode_jpeg(frame, settings.jpeg_quality)
            if not isinstance(encoded, bytes) or not encoded:
                raise ValueError("el codificador JPEG debe devolver bytes no vacíos")
            image_hash = _sha256_bytes(encoded)
            filename = (
                f"frame_{source_frame_index:08d}_t{timestamp_ns:016d}.jpg"
            )
            image_path = event_directory / filename
            previous = previous_by_index.get(source_frame_index)
            if previous is not None:
                if (
                    previous["timestamp_ns"] != timestamp_ns
                    or previous["image"] != filename
                    or previous["image_sha256"] != image_hash
                ):
                    raise ValueError(
                        f"el frame fuente cambió al reanudar: {source_frame_index}"
                    )
                if not image_path.is_file() or _sha256_bytes(image_path.read_bytes()) != image_hash:
                    raise ValueError(f"imagen parcial ausente o dañada: {image_path}")
                observed_existing_indices.add(source_frame_index)
                continue
            if image_path.exists():
                if image_path.read_bytes() != encoded:
                    raise FileExistsError(
                        "la imagen existente sin registro no coincide; "
                        f"no se sobrescribe: {image_path}"
                    )
            else:
                with image_path.open("xb") as image_file:
                    image_file.write(encoded)
                    image_file.flush()
                    os.fsync(image_file.fileno())
            record = {
                "type": "frame",
                "event_id": event_id,
                "subject": subject,
                "group": group,
                "split": split,
                "label": event.get("label"),
                "source_frame_index": source_frame_index,
                "timestamp_ns": timestamp_ns,
                "image": filename,
                "image_sha256": image_hash,
                "image_bytes": len(encoded),
            }
            frame_shape = getattr(frame, "shape", None)
            if frame_shape is not None and len(frame_shape) >= 2:
                record["image_height"] = int(frame_shape[0])
                record["image_width"] = int(frame_shape[1])
            ledger.write(_json_line(record))
            ledger.flush()
            os.fsync(ledger.fileno())
            previous_by_index[source_frame_index] = record
            observed_existing_indices.add(source_frame_index)
            frame_count += 1
            image_bytes += len(encoded)

    if not existing_indices.issubset(observed_existing_indices):
        raise ValueError(f"no se reconciliaron los frames existentes: {partial_path}")
    if selected_count == 0:
        raise ValueError(f"el evento no produjo fotogramas: {event_id}")
    footer = {
        "type": "complete",
        "frame_count": frame_count,
        "image_bytes": image_bytes,
    }
    with partial_path.open("a", encoding="utf-8", newline="\n") as ledger:
        ledger.write(_json_line(footer))
        ledger.flush()
        os.fsync(ledger.fileno())
    partial_path.rename(manifest_path)
    return {
        "event_id": event_id,
        "frame_count": frame_count,
        "image_bytes": image_bytes,
        "reused": False,
    }
