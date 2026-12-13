"""Cache full pose predictions from original videos or extracted JPG frames."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from itertools import islice
import json
from pathlib import Path
import sys
import time
from typing import Any, Iterator


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fallmonitor.contracts import FramePacket  # noqa: E402
from fallmonitor.experimentacion.fuentes_video import (  # noqa: E402
    iter_event_frames,
    source_files_sha256,
    urfall_source_coverage,
)
from fallmonitor.experimentacion.prediction_cache import (  # noqa: E402
    write_prediction_event,
)
from fallmonitor.experimentacion.predicciones import (  # noqa: E402
    InferenceSettings,
    cache_identity,
    load_video_events,
    manifest_events_sha256,
    sampled_frames,
    sha256_file,
)
from fallmonitor.pose import PoseAdapter  # noqa: E402


DEFAULT_VIDEO_ROOT = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "splits_v4.csv"
DEFAULT_EVENT_ALLOWLIST = (
    ROOT / "data" / "manifests" / "keypoints_l1280_split_v4.csv"
)
DEFAULT_TEMPORAL_DATASET_ROOT = ROOT / "artifacts" / "temporal_dataset"
DEFAULT_CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"


def _events_for_extracted_dataset(
    events: list[dict[str, Any]],
    *,
    temporal_dataset_root: Path,
    temporal_dataset_id: str,
) -> list[dict[str, Any]]:
    manifest_path = (
        temporal_dataset_root / temporal_dataset_id / "dataset_manifest.json"
    )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"falta el manifiesto del dataset temporal: {manifest_path}")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        document.get("schema_version") != 1
        or document.get("dataset_id") != temporal_dataset_id
        or document.get("dataset_kind") != "full"
    ):
        raise ValueError(f"el dataset temporal no es una extracción completa: {manifest_path}")
    included_by_id = {
        event["event_id"]: event for event in document.get("included_events", [])
    }
    excluded_by_id = {
        event["event_id"]: event for event in document.get("exclusions", [])
    }
    if set(included_by_id) & set(excluded_by_id):
        raise ValueError(f"evento incluido y excluido en {manifest_path}")

    selected = []
    for event in events:
        event_id = event["event_id"]
        if event_id in excluded_by_id:
            exclusion = excluded_by_id[event_id]
            if not isinstance(exclusion.get("reason"), str) or not exclusion["reason"].strip():
                raise ValueError(f"exclusión sin motivo en {manifest_path}: {event_id}")
            continue
        manifest_event = included_by_id.get(event_id)
        if manifest_event is None:
            raise ValueError(f"evento ausente del dataset temporal: {event_id}")
        for field in ("dataset", "subject", "group", "split", "label"):
            if manifest_event.get(field) != event.get(field):
                raise ValueError(f"metadato {field} no coincide en {manifest_path}")
        selected.append(event)
    return selected


def _read_extracted_frames(
    event: dict[str, Any],
    *,
    temporal_dataset_root: Path,
    temporal_dataset_id: str,
) -> tuple[str, dict[str, Any] | None, Iterator[tuple[int, int, Any]]]:
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("leer el dataset temporal requiere OpenCV") from error

    directory = (
        temporal_dataset_root
        / temporal_dataset_id
        / event["split"]
        / event["dataset"]
        / event["group"]
        / event["event_id"]
    )
    manifest_path = directory / "manifest.jsonl"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"falta el manifiesto extraído: {manifest_path}")
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    if (
        len(records) < 2
        or records[0].get("type") != "header"
        or records[-1].get("type") != "complete"
    ):
        raise ValueError(f"manifiesto extraído incompleto: {manifest_path}")
    header = records[0]
    for field in ("event_id", "dataset", "subject", "group", "split", "label"):
        expected = event.get(field)
        if header.get(field) != expected:
            raise ValueError(f"metadato {field} no coincide en {manifest_path}")
    if header.get("dataset_id") != temporal_dataset_id:
        raise ValueError(f"dataset_id no coincide en {manifest_path}")
    frame_records = [record for record in records[1:-1] if record.get("type") == "frame"]
    if len(frame_records) != records[-1].get("frame_count"):
        raise ValueError(f"número de frames incompleto en {manifest_path}")
    source_sha256 = header.get("source_sha256")
    if not isinstance(source_sha256, str) or len(source_sha256) != 64:
        raise ValueError(f"falta el hash de origen en {manifest_path}")

    def frames() -> Iterator[tuple[int, int, Any]]:
        previous_timestamp = -1
        previous_index = -1
        for record in frame_records:
            frame_index = record["source_frame_index"]
            timestamp_ns = record["timestamp_ns"]
            if frame_index <= previous_index or timestamp_ns <= previous_timestamp:
                raise ValueError(f"índice/timestamp no monotónico en {manifest_path}")
            previous_index = frame_index
            previous_timestamp = timestamp_ns
            image_name = Path(record["image"])
            if image_name.name != str(image_name) or image_name.suffix.lower() != ".jpg":
                raise ValueError(f"ruta de imagen inválida en {manifest_path}")
            image_path = directory / image_name
            if not image_path.is_file() or sha256_file(str(image_path)) != record["image_sha256"]:
                raise ValueError(f"imagen extraída dañada: {image_path}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"OpenCV no pudo leer la imagen: {image_path}")
            yield frame_index, timestamp_ns, image

    return source_sha256, header.get("source_coverage"), frames()


def _predict_frames(
    *,
    event: dict[str, Any],
    source_frames: Iterator[tuple[int, int, Any]],
    adapter: PoseAdapter,
    settings: InferenceSettings,
) -> Iterator[tuple[int, int, tuple[Any, ...]]]:
    frames = sampled_frames(
        source_frames, sample_fps=settings.sample_fps
    ) if settings.input_mode == "direct-video" else source_frames

    def make_packet(frame_index: int, timestamp_ns: int, image: Any) -> FramePacket:
        return FramePacket(
            frame_id=frame_index,
            event_ns=timestamp_ns,
            received_ns=time.monotonic_ns(),
            image=image,
            source_time_ns=timestamp_ns,
            source_time_origin=(
                "opencv_ffmpeg_pts"
                if event["source_type"] == "video"
                else "urfall_timestamp_csv"
            ),
        )

    if settings.batch_size == 1:
        for frame_index, timestamp_ns, image in frames:
            detections = adapter.detect(
                make_packet(frame_index, timestamp_ns, image),
                conf=settings.confidence,
                imgsz=settings.imgsz,
                device=settings.device,
                iou=settings.iou,
                max_det=settings.max_det,
            )
            yield frame_index, timestamp_ns, detections
        return

    while batch := list(islice(frames, settings.batch_size)):
        packets = [
            make_packet(frame_index, timestamp_ns, image)
            for frame_index, timestamp_ns, image in batch
        ]
        predictions = adapter.detect_batch(
            packets,
            conf=settings.confidence,
            imgsz=settings.imgsz,
            device=settings.device,
            iou=settings.iou,
            max_det=settings.max_det,
        )
        for (frame_index, timestamp_ns, _), detections in zip(batch, predictions):
            yield frame_index, timestamp_ns, detections


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Genera cachés JSONL completas de YOLO pose solo para train/val. "
            "No guarda fotogramas."
        )
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--event-allowlist", type=Path, default=DEFAULT_EVENT_ALLOWLIST)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    parser.add_argument(
        "--input-mode",
        choices=("direct-video", "extracted-images"),
        default="direct-video",
    )
    parser.add_argument("--temporal-dataset-root", type=Path, default=DEFAULT_TEMPORAL_DATASET_ROOT)
    parser.add_argument("--temporal-dataset-id")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="0")
    args = parser.parse_args(argv)

    try:
        if not args.weights.is_file():
            raise FileNotFoundError(f"no existe el peso local: {args.weights}")
        if args.input_mode == "extracted-images" and not args.temporal_dataset_id:
            raise ValueError("--temporal-dataset-id es obligatorio para extracted-images")
        settings = InferenceSettings(
            weights_sha256=sha256_file(str(args.weights)),
            imgsz=args.imgsz,
            sample_fps=args.sample_fps,
            confidence=args.confidence,
            iou=args.iou,
            device=args.device,
            max_det=args.max_det,
            batch_size=args.batch_size,
            input_mode=args.input_mode,
            temporal_dataset_id=(
                args.temporal_dataset_id
                if args.input_mode == "extracted-images"
                else None
            ),
        )
        events = load_video_events(
            args.manifest,
            args.video_root,
            split=args.split,
            event_allowlist_path=args.event_allowlist,
        )
        if settings.input_mode == "extracted-images":
            events = _events_for_extracted_dataset(
                events,
                temporal_dataset_root=args.temporal_dataset_root,
                temporal_dataset_id=settings.temporal_dataset_id or "",
            )
        unavailable = [event["event_id"] for event in events if event["video_path"] is None]
        if unavailable:
            raise ValueError(
                "faltan fuentes para los eventos seleccionados: "
                + ", ".join(unavailable[:10])
            )
        manifest_sha256 = manifest_events_sha256(events)
        cache_id = cache_identity(settings, manifest_sha256=manifest_sha256)
        adapter = PoseAdapter.from_weights(args.weights)

        for event in events:
            if settings.input_mode == "direct-video":
                source_sha256 = source_files_sha256(event)
                source_frames = iter_event_frames(event)
                if event["source_type"] == "urfall_zip_sequence":
                    event["source_coverage"] = urfall_source_coverage(event)
            else:
                source_sha256, source_coverage, source_frames = _read_extracted_frames(
                    event,
                    temporal_dataset_root=args.temporal_dataset_root,
                    temporal_dataset_id=settings.temporal_dataset_id or "",
                )
                event["source_coverage"] = source_coverage
            result = write_prediction_event(
                cache_root=args.cache_root,
                cache_id=cache_id,
                event=event,
                source_sha256=source_sha256,
                settings=asdict(settings),
                frames=_predict_frames(
                    event=event,
                    source_frames=source_frames,
                    adapter=adapter,
                    settings=settings,
                ),
            )
            print(
                f"{event['event_id']}: {result['frame_count']} frames"
                f"{' (reutilizada)' if result['reused'] else ''}"
            )
        print(f"cache_id={cache_id}")
        print(f"cache_root={args.cache_root / cache_id}")
        return 0
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
