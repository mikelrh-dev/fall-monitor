"""Audit, estimate, or build a separate 8 FPS temporal image dataset."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
import json
import itertools
import math
import os
from pathlib import Path
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fallmonitor.experimentacion.dataset_temporal import (  # noqa: E402
    TemporalDatasetSettings,
    temporal_dataset_id,
    write_temporal_dataset_manifest,
    write_event_dataset,
)
from fallmonitor.experimentacion.fuentes_video import (  # noqa: E402
    iter_event_frames,
    read_timestamp_table,
    source_files_sha256,
    urfall_source_coverage,
)
from fallmonitor.experimentacion.predicciones import (  # noqa: E402
    load_video_events,
    manifest_events_sha256,
    sampled_frames,
)


DEFAULT_VIDEO_ROOT = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "splits_v4.csv"
DEFAULT_EVENT_ALLOWLIST = (
    ROOT / "data" / "manifests" / "keypoints_l1280_split_v4.csv"
)
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "temporal_dataset"
DEFAULT_PILOT_OUTPUT_ROOT = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    / "Temp"
    / "opencode"
    / "fall-monitor-temporal-pilot"
)


def _opencv():
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("esta operación requiere OpenCV instalado") from error
    cv2.setNumThreads(1)
    return cv2


def _limit_extraction_cpu() -> dict[str, Any]:
    """Run extraction at idle priority on one logical CPU."""
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    maximum_affinity_index = ctypes.sizeof(ctypes.c_size_t) * 8 - 1
    cpu_index = min(max(0, (os.cpu_count() or 1) - 1), maximum_affinity_index)
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass.restype = ctypes.c_int
        kernel.SetProcessAffinityMask.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        kernel.SetProcessAffinityMask.restype = ctypes.c_int
        process_handle = kernel.GetCurrentProcess()
        if not kernel.SetPriorityClass(process_handle, 0x00000040):
            error = ctypes.get_last_error()
            raise RuntimeError(
                f"no se pudo limitar el proceso a prioridad IDLE (WinError {error})"
            )
        if not kernel.SetProcessAffinityMask(process_handle, 1 << cpu_index):
            error = ctypes.get_last_error()
            raise RuntimeError(
                f"no se pudo fijar la extracción a un procesador (WinError {error})"
            )
        priority = "IDLE"
    else:
        try:
            os.nice(10)
            os.sched_setaffinity(0, {cpu_index})
        except (AttributeError, OSError) as error:
            raise RuntimeError("no se pudo limitar la prioridad y afinidad de CPU") from error
        priority = "nice +10"
    _opencv()
    return {
        "priority": priority,
        "logical_cpu_count": os.cpu_count(),
        "affinity_cpu_index": cpu_index,
        "opencv_threads": 1,
        "gpu_used": False,
    }


def _encode_jpeg(frame: Any, quality: int) -> bytes:
    cv2 = _opencv()
    success, encoded = cv2.imencode(
        ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not success:
        raise RuntimeError("OpenCV no pudo codificar el fotograma como JPEG")
    return encoded.tobytes()


def _verify_pilot_event(
    event: dict[str, Any],
    *,
    event_directory: Path,
    settings: TemporalDatasetSettings,
) -> dict[str, Any]:
    import hashlib

    import cv2

    manifest_path = event_directory / "manifest.jsonl"
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
    ]
    if len(records) < 3 or records[0].get("type") != "header":
        raise ValueError(f"manifiesto piloto inválido: {manifest_path}")
    frame_records = [record for record in records[1:-1] if record.get("type") == "frame"]
    expected_frames = list(
        itertools.islice(
            sampled_frames(iter_event_frames(event), sample_fps=settings.sample_fps),
            settings.max_frames_per_event,
        )
    )
    if len(frame_records) != len(expected_frames):
        raise ValueError(f"el piloto perdió frames seleccionados: {manifest_path}")
    verified_bytes = 0
    for record, (frame_index, timestamp_ns, source_frame) in zip(
        frame_records, expected_frames, strict=True
    ):
        if (
            record.get("source_frame_index") != frame_index
            or record.get("timestamp_ns") != timestamp_ns
        ):
            raise ValueError(f"índice/timestamp no coincide con la fuente: {manifest_path}")
        image_path = event_directory / record["image"]
        encoded = image_path.read_bytes()
        if hashlib.sha256(encoded).hexdigest() != record["image_sha256"]:
            raise ValueError(f"checksum de imagen piloto incorrecto: {image_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"imagen JPG piloto no decodificable: {image_path}")
        expected_height, expected_width = source_frame.shape[:2]
        if (
            image.shape[:2] != (expected_height, expected_width)
            or record.get("image_height") != expected_height
            or record.get("image_width") != expected_width
        ):
            raise ValueError(f"dimensiones cambiaron en el piloto: {image_path}")
        verified_bytes += len(encoded)
    if records[-1].get("type") != "complete":
        raise ValueError(f"dataset piloto no está completo: {manifest_path}")
    return {
        "event_id": event["event_id"],
        "verified_images": len(frame_records),
        "verified_bytes": verified_bytes,
        "source_timestamps_match": True,
        "original_dimensions_match": True,
        "checksums_match": True,
    }


def _source_metadata(event: dict[str, Any]) -> dict[str, Any]:
    if event["source_type"] == "urfall_zip_sequence":
        timestamps = read_timestamp_table(event["timestamp_path"])
        coverage = urfall_source_coverage(event)
        values = sorted(timestamps.values())
        if not values or any(right <= left for left, right in zip(values, values[1:])):
            raise ValueError(f"URFall: timestamps inválidos en {event['event_id']}")
        return {
            "frame_count": coverage["timestamped_frame_count"],
            "source_frame_count": coverage["source_frame_count"],
            "untimed_frame_count": coverage["untimed_frame_count"],
            "source_complete": coverage["complete"],
            "duration_s": (values[-1] - values[0]) / 1000.0,
            "native_fps": (
                (coverage["timestamped_frame_count"] - 1)
                / ((values[-1] - values[0]) / 1000.0)
                if coverage["timestamped_frame_count"] > 1
                and values[-1] > values[0]
                else 0.0
            ),
            "width": None,
            "height": None,
        }

    cv2 = _opencv()
    capture = cv2.VideoCapture(str(event["video_path"]), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"no se pudo abrir {event['video_path']}")
    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if native_fps <= 0 or frame_count <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"metadatos de vídeo no válidos: {event['video_path']}")
    return {
        "frame_count": frame_count,
        "source_frame_count": frame_count,
        "untimed_frame_count": 0,
        "source_complete": True,
        "duration_s": frame_count / native_fps,
        "native_fps": native_fps,
        "width": width,
        "height": height,
    }


def _estimated_sample_count(metadata: dict[str, Any], sample_fps: float) -> int:
    if metadata["frame_count"] <= 1:
        return metadata["frame_count"]
    return (
        math.floor(
            (metadata["frame_count"] - 1)
            / metadata["native_fps"]
            * sample_fps
        )
        + 1
    )


def _estimate(
    events: list[dict[str, Any]],
    settings: TemporalDatasetSettings,
) -> dict[str, Any]:
    split_summary: dict[str, dict[str, Any]] = {
        split: {"events": 0, "source_frames": 0, "sampled_frames_estimate": 0, "duration_s": 0.0}
        for split in ("train", "val")
    }
    source_kinds: Counter[str] = Counter()
    fps_buckets: Counter[int] = Counter()
    dimensions: Counter[str] = Counter()
    source_bytes = 0
    metadata_by_event: dict[str, dict[str, Any]] = {}
    sampled_count_by_event: dict[str, int] = {}
    available = 0
    missing: list[str] = []
    incomplete_sources: list[dict[str, Any]] = []
    for event in events:
        if event["video_path"] is None:
            missing.append(event["event_id"])
            continue
        available += 1
        source_kinds[event["source_type"]] += 1
        metadata = _source_metadata(event)
        metadata_by_event[event["event_id"]] = metadata
        summary = split_summary[event["split"]]
        summary["events"] += 1
        summary["source_frames"] += metadata["source_frame_count"]
        summary["duration_s"] += metadata["duration_s"]
        if not metadata["source_complete"]:
            incomplete_sources.append(
                {
                    "event_id": event["event_id"],
                    "source_frame_count": metadata["source_frame_count"],
                    "timestamped_frame_count": metadata["frame_count"],
                    "untimed_frame_count": metadata["untimed_frame_count"],
                }
            )
        if event["source_type"] == "urfall_zip_sequence":
            timestamps = read_timestamp_table(event["timestamp_path"])
            count = sum(
                1
                for _ in sampled_frames(
                    (
                        (frame_number, timestamp_ms * 1_000_000, None)
                        for frame_number, timestamp_ms in sorted(timestamps.items())
                    ),
                    sample_fps=settings.sample_fps,
                )
            )
        else:
            count = _estimated_sample_count(metadata, settings.sample_fps)
        sampled_count_by_event[event["event_id"]] = count
        summary["sampled_frames_estimate"] += count
        if metadata["native_fps"] > 0:
            fps_buckets[round(metadata["native_fps"])] += 1
        if metadata["width"] and metadata["height"]:
            dimensions[f"{metadata['width']}x{metadata['height']}"] += 1
        paths = [Path(event["video_path"])]
        if event.get("timestamp_path"):
            paths.append(Path(event["timestamp_path"]))
        source_bytes += sum(path.stat().st_size for path in paths)

    sample_sizes: dict[str, list[int]] = defaultdict(list)
    sample_group_events: Counter[str] = Counter()
    dimension_by_event: dict[str, str] = {
        event["event_id"]: (
            f"{metadata['width']}x{metadata['height']}"
            if metadata["width"] and metadata["height"]
            else ""
        )
        for event in events
        if event["video_path"] is not None
        for metadata in (metadata_by_event[event["event_id"]],)
    }
    for event in events:
        if event["video_path"] is None:
            continue
        kind = event["source_type"]
        dimension = dimension_by_event.get(event["event_id"], "")
        group_key = f"{kind}:{dimension or 'unknown'}"
        sample_limit_per_event = 1 if kind == "urfall_zip_sequence" else 3
        if kind == "video" and sample_group_events[group_key] >= 3:
            continue
        sample_group_events[group_key] += 1
        frames_for_event = 0
        for _, _, frame in sampled_frames(
            iter_event_frames(event), sample_fps=settings.sample_fps
        ):
            if not dimension:
                dimension = f"{frame.shape[1]}x{frame.shape[0]}"
                dimension_by_event[event["event_id"]] = dimension
                group_key = f"{kind}:{dimension}"
            encoded = _encode_jpeg(frame, settings.jpeg_quality)
            sample_sizes[group_key].append(len(encoded))
            frames_for_event += 1
            if frames_for_event >= sample_limit_per_event:
                break

    total_samples = sum(
        summary["sampled_frames_estimate"] for summary in split_summary.values()
    )
    total_duration = sum(summary["duration_s"] for summary in split_summary.values())
    mean_jpeg_bytes: dict[str, int] = {}
    for kind, sizes in sample_sizes.items():
        if sizes:
            mean_jpeg_bytes[kind] = round(sum(sizes) / len(sizes))
    estimated_image_bytes = 0
    for kind, mean_size in mean_jpeg_bytes.items():
        kind_frames = sum(
            sampled_count_by_event[event["event_id"]]
            for event in events
            if event["video_path"] is not None
            and f"{event['source_type']}:{dimension_by_event.get(event['event_id'], 'unknown')}"
            == kind
        )
        estimated_image_bytes += kind_frames * mean_size
    estimated_metadata_bytes = total_samples * 600 + available * 500

    return {
        "available_events": available,
        "missing_event_ids": missing,
        "incomplete_timestamp_coverage": incomplete_sources,
        "source_kinds": dict(source_kinds),
        "native_fps_rounded": dict(sorted(fps_buckets.items())),
        "dimensions": dict(sorted(dimensions.items())),
        "source_bytes": source_bytes,
        "total_sampled_frames_estimate": total_samples,
        "total_duration_s": round(total_duration, 3),
        "split_summary": {
            split: {
                **summary,
                "duration_s": round(summary["duration_s"], 3),
            }
            for split, summary in split_summary.items()
        },
        "jpeg_sample_bytes_by_source": {
            kind: sizes for kind, sizes in sample_sizes.items()
        },
        "jpeg_mean_bytes_by_source": mean_jpeg_bytes,
        "jpeg_estimate_grouping": "source type and original frame dimensions",
        "estimated_jpeg_dataset_bytes": estimated_image_bytes,
        "estimated_jpeg_dataset_gib": round(
            estimated_image_bytes / (1024**3), 3
        ),
        "estimated_index_and_event_manifest_bytes": estimated_metadata_bytes,
        "estimated_total_dataset_gib": round(
            (estimated_image_bytes + estimated_metadata_bytes) / (1024**3), 3
        ),
        "estimated_processing_hours_at_frames_per_second": {
            str(rate): round(total_samples / rate / 3600, 2)
            for rate in (15, 30, 60)
        },
        "processing_rate_note": (
            "Escenarios aritméticos, no benchmark del YOLO26n-pose ni medición "
            "del hardware; el coste real se medirá cuando termine el entrenamiento."
        ),
    }


def _extract(
    *,
    events: list[dict[str, Any]],
    settings: TemporalDatasetSettings,
    output_root: Path,
    dataset_kind: str = "full",
    event_ids: list[str] | None = None,
    exclusion_ids: list[str] | None = None,
    exclusion_reason: str | None = None,
    exclusion_reasons: dict[str, str] | None = None,
) -> int:
    cpu_limits = _limit_extraction_cpu()
    event_ids = event_ids or []
    exclusion_ids = exclusion_ids or []
    exclusion_reasons = exclusion_reasons or {}
    if exclusion_reason and exclusion_reasons:
        raise ValueError("usa --exclude-reason o --exclude-event-reason, no ambos")
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("event_id duplicado en --event-id")
    if len(exclusion_ids) != len(set(exclusion_ids)):
        raise ValueError("event_id duplicado en --exclude-event-id")
    event_by_id = {event["event_id"]: event for event in events}
    unknown_ids = (set(event_ids) | set(exclusion_ids)) - set(event_by_id)
    if unknown_ids:
        raise ValueError(
            "event_id no autorizado o no presente en train/val: "
            + ", ".join(sorted(unknown_ids))
        )
    if set(event_ids) & set(exclusion_ids):
        raise ValueError("un evento no puede estar incluido y excluido")
    if dataset_kind == "pilot" and not event_ids:
        raise ValueError("el piloto requiere al menos un --event-id explícito")
    if dataset_kind == "full" and event_ids:
        raise ValueError("--event-id solo se aplica al modo pilot")
    if exclusion_ids and not exclusion_reason and not exclusion_reasons:
        raise ValueError(
            "--exclude-reason o --exclude-event-reason es obligatorio al excluir eventos"
        )
    if exclusion_reasons and set(exclusion_reasons) != set(exclusion_ids):
        raise ValueError(
            "cada evento excluido debe tener exactamente un motivo específico"
        )
    if any(not isinstance(reason, str) or not reason.strip() for reason in exclusion_reasons.values()):
        raise ValueError("cada motivo de exclusión debe ser texto no vacío")
    if exclusion_ids and dataset_kind != "full":
        raise ValueError("las exclusiones documentadas solo se permiten en modo extract")
    if event_ids:
        events = [event_by_id[event_id] for event_id in event_ids]
    events = [event for event in events if event["event_id"] not in exclusion_ids]
    exclusions = [
        {
            "event_id": event_id,
            "reason": (exclusion_reasons.get(event_id) or exclusion_reason or "").strip(),
        }
        for event_id in sorted(exclusion_ids)
    ]
    unavailable = [event["event_id"] for event in events if event["video_path"] is None]
    if unavailable:
        print(
            json.dumps({"error": "eventos sin fuente", "event_ids": unavailable[:20]}),
            file=sys.stderr,
        )
        return 2
    incomplete_sources = []
    for event in events:
        if event["source_type"] != "urfall_zip_sequence":
            continue
        coverage = urfall_source_coverage(event)
        event["source_coverage"] = coverage
        if not coverage["complete"]:
            incomplete_sources.append(
                {
                    "event_id": event["event_id"],
                    "untimed_indices": coverage["untimed_indices"],
                    "missing_indices": coverage["missing_indices"],
                }
            )
    if incomplete_sources:
        print(
            json.dumps(
                {
                    "error": (
                        "no se inicia la extracción: hay imágenes URFall sin "
                        "timestamps originales verificables"
                    ),
                    "incomplete_sources": incomplete_sources,
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    dataset_id = temporal_dataset_id(
        events_sha256=manifest_events_sha256(events),
        settings=settings,
        exclusions=exclusions,
    )
    dataset_manifest_path = write_temporal_dataset_manifest(
        output_root=output_root,
        dataset_id=dataset_id,
        settings=settings,
        events=events,
        exclusions=exclusions,
        dataset_kind=dataset_kind,
    )
    started_at = time.perf_counter()
    results = []
    for event in events:
        result = write_event_dataset(
            output_root=output_root,
            dataset_id=dataset_id,
            event=event,
            frames=iter_event_frames(event),
            source_sha256=source_files_sha256(event),
            settings=settings,
            encode_jpeg=_encode_jpeg,
        )
        results.append(result)
    extraction_elapsed = time.perf_counter() - started_at
    pilot_verification = []
    verification_elapsed = 0.0
    if dataset_kind == "pilot":
        verification_started = time.perf_counter()
        for event in events:
            event_directory = (
                output_root
                / dataset_id
                / event["split"]
                / event["dataset"]
                / event["group"]
                / event["event_id"]
            )
            pilot_verification.append(
                _verify_pilot_event(
                    event,
                    event_directory=event_directory,
                    settings=settings,
                )
            )
        verification_elapsed = time.perf_counter() - verification_started
    print(
        json.dumps(
            {
                "dataset_id": dataset_id,
                "output_root": str(output_root / dataset_id),
                "dataset_manifest": str(dataset_manifest_path),
                "dataset_kind": dataset_kind,
                "events": len(results),
                "frames": sum(result["frame_count"] for result in results),
                "image_bytes": sum(result["image_bytes"] for result in results),
                "elapsed_seconds": round(extraction_elapsed, 3),
                "frames_per_second": round(
                    sum(result["frame_count"] for result in results)
                    / max(extraction_elapsed, 0.001),
                    2,
                ),
                "pilot_verification_seconds": round(verification_elapsed, 3),
                "pilot_verification": pilot_verification,
                "cpu_limits": cpu_limits,
                "exclusions": exclusions,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Audita o prepara un dataset temporal train/val independiente "
            "del dataset de entrenamiento de YOLO."
        )
    )
    parser.add_argument(
        "--mode", choices=("estimate", "pilot", "extract"), default="estimate"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--event-allowlist", type=Path, default=DEFAULT_EVENT_ALLOWLIST)
    parser.add_argument("--video-root", type=Path, default=DEFAULT_VIDEO_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--pilot-output-root", type=Path, default=DEFAULT_PILOT_OUTPUT_ROOT)
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--max-frames-per-event", type=int, default=24)
    parser.add_argument(
        "--event-id",
        action="append",
        help="evento train/val explícito; obligatorio para pilot",
    )
    parser.add_argument(
        "--exclude-event-id",
        action="append",
        help="exclusión explícita del dataset; solo se aplica a extract",
    )
    parser.add_argument(
        "--exclude-reason",
        help="motivo persistido junto a cada evento excluido",
    )
    parser.add_argument(
        "--exclude-event-reason",
        action="append",
        metavar="EVENT_ID=REASON",
        help="motivo específico persistido para una exclusión; se puede repetir",
    )
    args = parser.parse_args(argv)

    try:
        settings = TemporalDatasetSettings(
            sample_fps=args.sample_fps,
            jpeg_quality=args.jpeg_quality,
            max_frames_per_event=(
                args.max_frames_per_event if args.mode == "pilot" else None
            ),
        )
        events = load_video_events(
            args.manifest,
            args.video_root,
            split=args.split,
            event_allowlist_path=args.event_allowlist,
        )
        exclusion_reasons: dict[str, str] = {}
        for value in args.exclude_event_reason or []:
            event_id, separator, reason = value.partition("=")
            event_id = event_id.strip()
            reason = reason.strip()
            if not separator or not event_id or not reason:
                raise ValueError(
                    "--exclude-event-reason requiere EVENT_ID=REASON no vacío"
                )
            if event_id in exclusion_reasons:
                raise ValueError(
                    f"motivo de exclusión duplicado para {event_id}"
                )
            exclusion_reasons[event_id] = reason
        if args.mode == "estimate":
            if (
                args.event_id
                or args.exclude_event_id
                or args.exclude_reason
                or args.exclude_event_reason
            ):
                raise ValueError("las opciones de evento no se aplican al modo estimate")
            print(json.dumps(_estimate(events, settings), ensure_ascii=False, indent=2))
            return 0
        if args.mode == "pilot" and (
            args.exclude_event_id or args.exclude_event_reason
        ):
            raise ValueError("usa eventos explícitos, no exclusiones, en modo pilot")
        return _extract(
            events=events,
            settings=settings,
            output_root=(
                args.pilot_output_root if args.mode == "pilot" else args.output_root
            ),
            dataset_kind="pilot" if args.mode == "pilot" else "full",
            event_ids=args.event_id,
            exclusion_ids=args.exclude_event_id,
            exclusion_reason=args.exclude_reason,
            exclusion_reasons=exclusion_reasons,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
