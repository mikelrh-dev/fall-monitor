"""Read source video frames and preserve decoder/source timestamps."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import re
from typing import Any, Callable, Iterator, Mapping
import warnings
from zipfile import ZipFile

from fallmonitor.experimentacion.predicciones import sampled_frames, sha256_file


_URFALL_FRAME_NUMBER = re.compile(r"-(\d+)$")


def read_timestamp_table(path: str | Path) -> dict[int, int]:
    """Read URFall's one-based frame number and source millisecond timestamp."""
    timestamps: dict[int, int] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for row in csv.reader(source):
            if len(row) < 2:
                raise ValueError(f"fila de timestamp URFall incompleta: {row!r}")
            try:
                frame_number = int(row[0])
                timestamp_ms = int(row[1])
            except ValueError as error:
                raise ValueError(f"timestamp URFall inválido: {row!r}") from error
            if frame_number < 1 or timestamp_ms < 0:
                raise ValueError(f"timestamp URFall fuera de rango: {row!r}")
            if frame_number in timestamps:
                raise ValueError(f"número de frame URFall duplicado: {frame_number}")
            timestamps[frame_number] = timestamp_ms
    return timestamps


def source_files_sha256(event: Mapping[str, Any]) -> str:
    """Fingerprint the source video and any external timestamp table."""
    digest = hashlib.sha256()
    paths = [Path(event["video_path"])]
    if event.get("timestamp_path"):
        paths.append(Path(event["timestamp_path"]))
    for path in paths:
        path_hash = sha256_file(str(path))
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(path_hash))
    return digest.hexdigest()


def _urfall_image_number(member_name: str) -> int:
    match = _URFALL_FRAME_NUMBER.search(Path(member_name).stem)
    if match is None:
        raise ValueError(f"nombre de frame URFall sin índice: {member_name}")
    return int(match.group(1))


def urfall_source_coverage(event: Mapping[str, Any]) -> dict[str, Any]:
    """Compare archived PNG indices with those carrying an original timestamp."""
    timestamps = read_timestamp_table(event["timestamp_path"])
    with ZipFile(event["video_path"]) as archive:
        members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".png")
        ]
    indexed_members = {
        _urfall_image_number(member.filename): member for member in members
    }
    source_indices = set(indexed_members)
    timestamp_indices = set(timestamps)
    missing_images = sorted(timestamp_indices - source_indices)
    untimed_images = sorted(source_indices - timestamp_indices)
    expected_count = int(event.get("n_frames_source") or 0)
    complete = not missing_images and not untimed_images
    if expected_count:
        complete = complete and len(source_indices) == expected_count
    return {
        "source_frame_count": len(source_indices),
        "timestamped_frame_count": len(timestamp_indices & source_indices),
        "untimed_frame_count": len(untimed_images),
        "missing_source_frame_count": len(missing_images),
        "manifest_source_frame_count": expected_count or None,
        "complete": complete,
        "untimed_indices": untimed_images,
        "missing_indices": missing_images,
    }


def iter_urfall_frames(
    event: Mapping[str, Any],
    *,
    decode_image: Callable[[bytes], Any] | None = None,
) -> Iterator[tuple[int, int, Any]]:
    """Yield original URFall PNGs in memory with their sidecar timestamps."""
    if not event.get("timestamp_path"):
        raise ValueError("la secuencia URFall requiere un sidecar de timestamps")
    if decode_image is None:
        try:
            import cv2
            import numpy as np
        except ImportError as error:
            raise RuntimeError("URFall requiere OpenCV y NumPy para decodificar PNG") from error

        def decode_image(payload: bytes) -> Any:
            image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("OpenCV no pudo decodificar un frame PNG de URFall")
            return image

    timestamps_ms = read_timestamp_table(event["timestamp_path"])
    with ZipFile(event["video_path"]) as archive:
        members = [
            member
            for member in archive.infolist()
            if not member.is_dir() and member.filename.lower().endswith(".png")
        ]
        indexed_members = sorted(
            ((_urfall_image_number(member.filename), member) for member in members),
            key=lambda item: item[0],
        )
        member_numbers = {number for number, _ in indexed_members}
        if not set(timestamps_ms).issubset(member_numbers):
            raise ValueError(
                "el sidecar URFall referencia frames PNG que no existen"
            )
        previous_timestamp_ns = -1
        for frame_number, member in indexed_members:
            if frame_number not in timestamps_ms:
                continue
            timestamp_ns = timestamps_ms[frame_number] * 1_000_000
            if timestamp_ns <= previous_timestamp_ns:
                raise ValueError("los timestamps originales de URFall no son crecientes")
            previous_timestamp_ns = timestamp_ns
            yield frame_number, timestamp_ns, decode_image(archive.read(member))


def iter_video_frames(event: Mapping[str, Any]) -> Iterator[tuple[int, int, Any]]:
    """Decode video frames in order and read each source PTS from OpenCV/FFmpeg."""
    try:
        import cv2
    except ImportError as error:
        raise RuntimeError("la lectura de vídeos requiere OpenCV") from error

    capture = cv2.VideoCapture(str(event["video_path"]), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"no se pudo abrir el vídeo: {event['video_path']}")
    frame_index = 0
    previous_timestamp_ns = -1
    expected_frame_count = int(event.get("n_frames_source") or 0)
    try:
        while True:
            success, frame = capture.read()
            if not success or frame is None:
                break
            timestamp_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))
            if timestamp_ms < 0:
                raise ValueError("OpenCV devolvió un timestamp negativo")
            timestamp_ns = round(timestamp_ms * 1_000_000)
            if timestamp_ns <= previous_timestamp_ns:
                raise ValueError(
                    "el vídeo no expone timestamps originales estrictamente crecientes"
                )
            previous_timestamp_ns = timestamp_ns
            yield frame_index, timestamp_ns, frame
            frame_index += 1
        if expected_frame_count and frame_index != expected_frame_count:
            warnings.warn(
                f"el vídeo decodificó {frame_index} frames; el manifiesto "
                f"declara {expected_frame_count}: {event['video_path']}",
                RuntimeWarning,
                stacklevel=2,
            )
    finally:
        capture.release()


def iter_event_frames(event: Mapping[str, Any]) -> Iterator[tuple[int, int, Any]]:
    if event.get("source_type") == "urfall_zip_sequence":
        yield from iter_urfall_frames(event)
    elif event.get("source_type") == "video":
        yield from iter_video_frames(event)
    else:
        raise ValueError(f"no hay fuente de vídeo disponible para {event.get('event_id')}")


def iter_sampled_event_frames(
    event: Mapping[str, Any],
    *,
    sample_fps: float,
) -> Iterator[tuple[int, int, Any]]:
    yield from sampled_frames(iter_event_frames(event), sample_fps=sample_fps)
