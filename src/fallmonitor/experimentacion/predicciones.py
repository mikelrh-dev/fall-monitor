"""Identidades estables y registros JSON sin pérdida para predicciones de vídeo."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from fallmonitor.contracts import Detection


CACHE_SCHEMA_VERSION = 1
VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".m4v")


@dataclass(frozen=True)
class InferenceSettings:
    """Ajustes de inferencia de una predicción cacheada."""
    weights_sha256: str
    imgsz: int = 1280
    sample_fps: float = 8.0  # régimen histórico de predicciones; el visor usa 15 FPS
    confidence: float = 0.25
    iou: float = 0.7
    device: str = "0"
    max_det: int = 300
    batch_size: int = 1
    input_mode: str = "direct-video"
    temporal_dataset_id: str | None = None

    def __post_init__(self) -> None:
        if (
            len(self.weights_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.weights_sha256)
        ):
            raise ValueError("weights_sha256 debe ser un SHA-256 hexadecimal")
        if isinstance(self.imgsz, bool) or not isinstance(self.imgsz, int) or self.imgsz <= 0:
            raise ValueError("imgsz debe ser un entero positivo")
        if (
            isinstance(self.sample_fps, bool)
            or not isinstance(self.sample_fps, (int, float))
            or not math.isfinite(self.sample_fps)
            or self.sample_fps <= 0
        ):
            raise ValueError("sample_fps debe ser finito y positivo")
        for value, name in ((self.confidence, "confidence"), (self.iou, "iou")):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                raise ValueError(f"{name} debe estar en [0, 1]")
        if isinstance(self.max_det, bool) or not isinstance(self.max_det, int) or self.max_det <= 0:
            raise ValueError("max_det debe ser un entero positivo")
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise ValueError("batch_size debe ser un entero positivo")
        if not self.device:
            raise ValueError("device no puede estar vacío")
        if self.input_mode not in ("direct-video", "extracted-images"):
            raise ValueError("input_mode debe ser direct-video o extracted-images")
        if self.input_mode == "extracted-images" and not self.temporal_dataset_id:
            raise ValueError(
                "temporal_dataset_id es obligatorio para extracted-images"
            )
        if self.input_mode == "direct-video" and self.temporal_dataset_id is not None:
            raise ValueError(
                "temporal_dataset_id no se aplica al modo direct-video"
            )


def sha256_file(path: str) -> str:
    """Calcula el SHA-256 de un fichero por bloques."""
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_identity(settings: InferenceSettings, *, manifest_sha256: str) -> str:
    """Deriva la identidad de la caché desde ajustes y manifiesto."""
    if (
        len(manifest_sha256) != 64
        or any(character not in "0123456789abcdef" for character in manifest_sha256)
    ):
        raise ValueError("manifest_sha256 debe ser un SHA-256 hexadecimal")
    identity = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "settings": asdict(settings),
        "manifest_sha256": manifest_sha256,
    }
    canonical = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def serialize_frame_prediction(
    *,
    event: Mapping[str, Any],
    frame_index: int,
    timestamp_ns: int,
    detections: Sequence[Detection],
) -> dict[str, Any]:
    """Serializa la predicción de un fotograma a un registro."""
    if frame_index < 0:
        raise ValueError("frame_index debe ser no negativo")
    if timestamp_ns < 0:
        raise ValueError("timestamp_ns debe ser no negativo")
    required = ("event_id", "subject", "group", "split")
    missing = [field for field in required if not event.get(field)]
    if missing:
        raise ValueError(f"faltan metadatos de evento: {', '.join(missing)}")
    if event["split"] not in ("train", "val"):
        raise ValueError("solo se permiten eventos train y val")

    serialized_detections = []
    for detection in detections:
        serialized_detections.append(
            {
                "bbox_xyxy": list(detection.bbox),
                "confidence": detection.confidence,
                "keypoints": [
                    [point.x, point.y, point.confidence]
                    for point in detection.keypoints
                ],
            }
        )
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "event_id": event["event_id"],
        "subject": event["subject"],
        "group": event["group"],
        "split": event["split"],
        "frame_index": frame_index,
        "timestamp_ns": timestamp_ns,
        "detections": serialized_detections,
    }


def load_video_events(
    manifest_path: str | Path,
    video_root: str | Path,
    *,
    split: str = "both",
    event_allowlist_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Resolve authorized train/val events to original videos or URFall archives."""
    if split not in ("train", "val", "both"):
        raise ValueError("split debe ser train, val o both")
    root = Path(video_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"video_root no es un directorio: {root}")

    allowed_events: set[tuple[str, str]] | None = None
    if event_allowlist_path is not None:
        allowed_events = set()
        with Path(event_allowlist_path).open(
            encoding="utf-8-sig", newline=""
        ) as allowlist:
            for row in csv.DictReader(allowlist):
                event_split = row.get("split")
                if event_split not in ("train", "val"):
                    continue
                event_id = row.get("event_id", "")
                if not event_id:
                    raise ValueError("allowlist train/val sin event_id")
                key = (event_id, event_split)
                if key in allowed_events:
                    raise ValueError(f"event_id duplicado en allowlist: {event_id}")
                allowed_events.add(key)

    events: list[dict[str, Any]] = []
    seen_events: set[tuple[str, str]] = set()
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            event_split = row.get("split")
            if event_split not in ("train", "val"):
                continue
            if split != "both" and event_split != split:
                continue
            event_key = (row.get("event_id", ""), event_split)
            if allowed_events is not None and event_key not in allowed_events:
                continue
            if event_key in seen_events:
                raise ValueError(f"evento duplicado en manifiesto: {event_key[0]}")
            seen_events.add(event_key)
            group = row.get("group", "")
            event: dict[str, Any] = {
                "event_id": row.get("event_id", ""),
                "dataset": row.get("dataset", ""),
                "subject": row.get("subject") or group,
                "group": group,
                "split": event_split,
                "label": row.get("label_norm", ""),
                "video": row.get("video", ""),
                "frames_path": row.get("frames_path", ""),
                "n_frames": row.get("n_frames", ""),
                "n_frames_source": row.get("n_frames_source", ""),
                "fps_muestreo": row.get("fps_muestreo", ""),
                "duracion_s": row.get("duracion_s", ""),
                "video_path": None,
                "timestamp_path": None,
                "source_type": "missing",
            }
            if not all(event[key] for key in ("event_id", "dataset", "group", "video")):
                raise ValueError("fila train/val sin identidad completa de evento")
            relative = Path(event["frames_path"])
            parts = relative.parts[1:] if relative.parts and relative.parts[0].lower() == "frozen" else relative.parts
            event_directory = root.joinpath(*parts)

            if event["dataset"].lower() == "urfall":
                sequence_id = str(event["video"])
                folder = "adl" if sequence_id.lower().startswith("adl-") else "caidas"
                archive = root / "urfall" / folder / f"{sequence_id}-cam0-rgb.zip"
                timestamps = root / "urfall" / "metadatos" / "tiempos" / f"{sequence_id}-data.csv"
                if archive.is_file() and timestamps.is_file():
                    event["video_path"] = archive.resolve()
                    event["timestamp_path"] = timestamps.resolve()
                    event["source_type"] = "urfall_zip_sequence"
            else:
                candidates: list[Path] = []
                if event_directory.is_dir():
                    candidates.extend(
                        path
                        for path in event_directory.iterdir()
                        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
                    )
                if not candidates:
                    candidates.extend(
                        candidate
                        for suffix in VIDEO_SUFFIXES
                        if (candidate := event_directory.with_suffix(suffix)).is_file()
                    )
                unique_candidates = sorted({candidate.resolve() for candidate in candidates})
                if len(unique_candidates) > 1:
                    raise ValueError(
                        f"evento {event['event_id']} tiene varios vídeos originales"
                    )
                if unique_candidates:
                    event["video_path"] = unique_candidates[0]
                    event["source_type"] = "video"
            events.append(event)
    if allowed_events is not None:
        expected = {
            key for key in allowed_events if split == "both" or key[1] == split
        }
        missing = expected - seen_events
        if missing:
            raise ValueError(
                f"el manifiesto de fuentes no contiene {len(missing)} eventos permitidos"
            )
    return events


def manifest_events_sha256(events: Sequence[Mapping[str, Any]]) -> str:
    """Aplica hash solo a las asignaciones train/val de eventos seleccionadas y autorizadas."""
    rows = [
        {
            field: event.get(field)
            for field in (
                "event_id",
                "dataset",
                "split",
                "subject",
                "group",
                "video",
                "frames_path",
                "label",
            )
        }
        for event in events
    ]
    canonical = json.dumps(
        rows, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sampled_frames(
    frames: Sequence[tuple[int, int, Any]] | Any,
    *,
    sample_fps: float,
) -> Iterator[tuple[int, int, Any]]:
    """Selecciona fotogramas existentes en una rejilla temporal de salida sin interpolación."""
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("sample_fps debe ser finito y positivo")
    interval_ns = 1_000_000_000 / sample_fps
    next_sample_ns = 0.0
    previous_timestamp_ns: int | None = None
    previous_frame_index: int | None = None
    for frame_index, timestamp_ns, frame in frames:
        if (
            isinstance(frame_index, bool)
            or not isinstance(frame_index, int)
            or frame_index < 0
            or isinstance(timestamp_ns, bool)
            or not isinstance(timestamp_ns, int)
            or timestamp_ns < 0
        ):
            raise ValueError("índice y timestamp deben ser enteros no negativos")
        if previous_timestamp_ns is not None and timestamp_ns <= previous_timestamp_ns:
            raise ValueError("los timestamps originales deben ser estrictamente crecientes")
        if previous_frame_index is not None and frame_index <= previous_frame_index:
            raise ValueError("los índices originales deben ser estrictamente crecientes")
        previous_timestamp_ns = timestamp_ns
        previous_frame_index = frame_index
        if timestamp_ns + 0.5 >= next_sample_ns:
            yield frame_index, timestamp_ns, frame
            while next_sample_ns <= timestamp_ns:
                next_sample_ns += interval_ns
