"""Cache -> tracks trace glue for S25/O1 (experimental, read-only reuse).

Streams cached prediction files (one event at a time) through the *real*
visor shadow-rule engine (`crear_motor_prueba`, multi-track enabled) and
writes one interleaved frame/track JSONL trace per event plus a manifest
index. Track identity, postures and fall states come only from the motor:
no association is invented and no frame is fabricated. An absent track
produces no track row; the per-frame row makes the absence explicit, and a
read-only ``absent_track`` row is added only when that track still holds a
live fall candidate.

Record schema (every row carries ``record_kind``):

* ``frame``: event_id, dataset, label, split, frame_index (verbatim from
  the cache frame, else its position), frame_position (0-based position in
  file order), timestamp_ns (verbatim), session_id (= event_id),
  n_detections_raw, n_tracks_present, tracks_empty, empty_reason
  (top-level tracking reason, only when tracks are empty, else null),
  fall_primario_evento/status/reason (top-level primary-track fall update
  of this frame; the calibrator's predicted-fall criterion) and
  fall_primario_candidate_trace (that update's additive candidate trace
  as a plain dict, or null). The manifest
  keeps both ``predicted_fall`` (any-track confirmation in the event) and
  ``predicted_fall_primario`` (primary criterion); they can diverge at
  frame level when a larger latched-CONFIRMED track masks a newly
  confirming smaller track as primary (verified on the definitive cache:
  event-level agreement 670/670, frame-level divergence in 4 events).
* ``track``: the frame identity fields plus track_id, continuous, hits,
  bbox/confidence/keypoints verbatim, raw_posture/raw_reason,
  stabilized_posture/stabilized_reason, fall_status/fall_reason,
  fall_event_ns/fall_onset_estimate_ns (only when CONFIRMED, else null),
  fall_candidate_trace (the track update's additive candidate trace as a
  plain dict, or null),
  geometry verbatim from ``raw_posture.features`` (per-side points and
  angles, torso length, bbox aspect ratio/height; nulls when absent).
* ``absent_track``: the frame identity fields plus track_id and
  fall_candidate_trace (a read-only candidate snapshot of a track that is
  absent in this frame as a plain dict; candidate_outcome distinguishes
  ``track_ausente`` from ``track_expirado``). It never replaces or alters
  the frame/track rows; one row per absent track with a live candidate.

Glue-derived values are prefixed ``glue_`` so they can never be mistaken
for motor-internal state: ``glue_dt_since_track_last_seen_ns``,
``glue_frames_since_track_seen``, ``glue_track_age_ns`` and
``glue_candidate_transition_inferred`` (candidate entry/exit *inferred*
from fall-status transitions between consecutive rows of the same track;
the motor's private candidate internals are never read).

Timestamps are consumed in file order and never sorted or interpolated;
a regression surfaces through the motor's own handling (the frame comes
back with no tracks). ``trazar_cache`` refuses any split other than
``train`` unless ``permitir_split_no_train=True`` is passed explicitly.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from entrega_v2.reglas.configuracion import (  # noqa: E402
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
    load_shadow_rule_settings,
)
from entrega_v2.reglas.evento_caida import FallStatus  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402
from motor_prueba import CONFIG_PATH as VISOR_CONFIG_PATH  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

_SECTION_TYPES = {
    "posture": PostureRuleSettings,
    "tracking": TrackingRuleSettings,
    "stabilization": StabilizationRuleSettings,
    "fall": FallRuleSettings,
}


def configuracion_con_overlay(
    overlay: Mapping[str, Any] | None,
) -> ShadowRuleSettings:
    """Visor settings with a validated per-section overlay applied.

    Unlike ``shadow_rule_settings_from_mapping`` (which starts from the
    dataclass defaults), the overlay always starts from
    ``configs/visor_prueba.json`` and only replaces the listed fields.
    Unknown sections or fields raise ``ValueError`` with the same
    semantics as the shared mapping validation.
    """
    if overlay is None:
        overlay = {}
    if not isinstance(overlay, Mapping):
        raise ValueError("el overlay debe ser un objeto JSON")
    unknown_sections = set(overlay) - set(_SECTION_TYPES)
    if unknown_sections:
        raise ValueError(
            "secciones desconocidas en configuración del motor: "
            + ", ".join(sorted(unknown_sections))
        )
    base = load_shadow_rule_settings(VISOR_CONFIG_PATH)
    updates = {}
    for section in _SECTION_TYPES:
        section_values = overlay.get(section, {})
        if not isinstance(section_values, Mapping):
            raise ValueError(f"{section} debe ser un objeto")
        known_fields = {item.name for item in fields(_SECTION_TYPES[section])}
        unknown_fields = set(section_values) - known_fields
        if unknown_fields:
            raise ValueError(
                f"parámetros desconocidos en {section}: "
                + ", ".join(sorted(unknown_fields))
            )
        if section_values:
            updates[section] = replace(
                getattr(base, section), **dict(section_values)
            )
    return replace(base, **updates) if updates else base


def motor_con_overlay(overlay: Mapping[str, Any] | None = None) -> ShadowRuleEngine:
    """Fresh visor engine with ``overlay`` applied on the visor config."""
    return ShadowRuleEngine(settings=configuracion_con_overlay(overlay))


def _candidate_trace_dict(trace):
    return asdict(trace) if trace is not None else None


def _point(value):
    return list(value) if value is not None else None


def _side_geometry(side):
    return {
        "shoulder": _point(side.shoulder),
        "hip": _point(side.hip),
        "knee": _point(side.knee),
        "ankle": _point(side.ankle),
        "trunk_angle_deg": side.trunk_angle_deg,
        "hip_angle_deg": side.hip_angle_deg,
        "knee_angle_deg": side.knee_angle_deg,
        "thigh_angle_deg": side.thigh_angle_deg,
        "torso_length_px": side.torso_length_px,
    }


def _geometry(raw_posture):
    if raw_posture is None:
        return {
            "left": _side_geometry(_EmptySide()),
            "right": _side_geometry(_EmptySide()),
            "bbox_aspect_ratio": None,
            "bbox_height_px": None,
        }
    features = raw_posture.features
    return {
        "left": _side_geometry(features.left),
        "right": _side_geometry(features.right),
        "bbox_aspect_ratio": features.bbox_aspect_ratio,
        "bbox_height_px": features.bbox_height_px,
    }


class _EmptySide:
    shoulder = hip = knee = ankle = None
    trunk_angle_deg = hip_angle_deg = knee_angle_deg = None
    thigh_angle_deg = torso_length_px = None


def trazar_evento(
    header: Mapping[str, Any],
    frames: Sequence[Mapping[str, Any]],
    motor_factory: Callable[[], ShadowRuleEngine] = crear_motor_prueba,
) -> Iterator[dict[str, Any]]:
    """Trace one event through a fresh engine, frame by frame.

    ``motor_factory`` must return a multi-track engine (the visor factory
    does); track rows are consumed from ``update.tracks``, never from the
    top-level primary fields alone.
    """
    engine = motor_factory()
    event_id = str(header["event_id"])
    dataset = str(header.get("dataset") or "unknown")
    label = str(header.get("label") or "")
    split = str(header.get("split") or "")
    last_seen: dict[int, tuple[int, int]] = {}
    first_seen: dict[int, int] = {}
    previous_fall_status: dict[int, str] = {}

    for position, frame in enumerate(frames):
        timestamp_ns = frame["timestamp_ns"]
        raw_detections = frame.get("detections") or []
        detections = tuple(_detection_from_record(r) for r in raw_detections)
        update = engine.update(
            detections, event_ns=timestamp_ns, session_id=event_id
        )
        identity = {
            "event_id": event_id,
            "dataset": dataset,
            "label": label,
            "split": split,
            "frame_index": frame.get("frame_index", position),
            "frame_position": position,
            "timestamp_ns": timestamp_ns,
            "session_id": event_id,
        }
        tracks = update.tracks
        yield {
            "record_kind": "frame",
            **identity,
            "n_detections_raw": len(raw_detections),
            "n_tracks_present": len(tracks),
            "tracks_empty": not tracks,
            "empty_reason": update.tracking.reason if not tracks else None,
            "fall_primario_evento": update.fall.event is not None,
            "fall_primario_status": update.fall.status.value,
            "fall_primario_reason": update.fall.reason,
            "fall_primario_candidate_trace": _candidate_trace_dict(
                update.fall.candidate_trace
            ),
        }
        for track in tracks:
            fall_status = track.fall.status.value
            confirmed = (
                track.fall.status is FallStatus.CONFIRMED
                and track.fall.event is not None
            )
            previous_seen = last_seen.get(track.track_id)
            previous_status = previous_fall_status.get(track.track_id)
            if previous_status is None or previous_status == fall_status:
                transition = None
            elif fall_status == FallStatus.CANDIDATE.value:
                transition = "candidate_entered_inferred"
            elif previous_status == FallStatus.CANDIDATE.value:
                transition = "candidate_exited_inferred"
            else:
                transition = None
            yield {
                "record_kind": "track",
                **identity,
                "track_id": track.track_id,
                "continuous": track.continuous,
                "hits": track.hits,
                "bbox": list(track.detection.bbox),
                "confidence": track.detection.confidence,
                "keypoints": [
                    [kp.x, kp.y, kp.confidence] for kp in track.detection.keypoints
                ],
                "raw_posture": (
                    track.raw_posture.posture.value
                    if track.raw_posture is not None
                    else None
                ),
                "raw_reason": (
                    track.raw_posture.reason if track.raw_posture is not None else None
                ),
                "stabilized_posture": track.stabilized_posture.posture.value,
                "stabilized_reason": track.stabilized_posture.reason,
                "fall_status": fall_status,
                "fall_reason": track.fall.reason,
                "fall_event_ns": track.fall.event.event_ns if confirmed else None,
                "fall_onset_estimate_ns": (
                    track.fall.event.onset_estimate_ns if confirmed else None
                ),
                "fall_candidate_trace": _candidate_trace_dict(
                    track.fall.candidate_trace
                ),
                "geometry": _geometry(track.raw_posture),
                "glue_dt_since_track_last_seen_ns": (
                    timestamp_ns - previous_seen[0] if previous_seen else None
                ),
                "glue_frames_since_track_seen": (
                    position - previous_seen[1] if previous_seen else None
                ),
                "glue_track_age_ns": timestamp_ns
                - first_seen.setdefault(track.track_id, timestamp_ns),
                "glue_candidate_transition_inferred": transition,
            }
            last_seen[track.track_id] = (timestamp_ns, position)
            previous_fall_status[track.track_id] = fall_status
        for absent in update.absent_candidates:
            yield {
                "record_kind": "absent_track",
                **identity,
                "track_id": absent.track_id,
                "fall_candidate_trace": _candidate_trace_dict(absent.trace),
            }


def trazar_cache(
    cache_root: str | Path,
    cache_id: str,
    split: str,
    salida_dir: str | Path,
    limite: int | None = None,
    *,
    motor_factory: Callable[[], ShadowRuleEngine] | None = None,
    overlay: Mapping[str, Any] | None = None,
    permitir_split_no_train: bool = False,
) -> list[dict[str, Any]]:
    """Stream a cached split into per-event track traces plus a manifest.

    Writes ``<salida_dir>/tracks/<split>/<event_id>.jsonl`` per event and
    one line per event in ``<salida_dir>/manifest.jsonl``. ``split`` must
    be ``"train"`` unless ``permitir_split_no_train=True``; the default
    factory is the visor motor, or ``motor_con_overlay(overlay)`` when an
    overlay is given. Returns the manifest entries in processed order.
    """
    if split != "train" and not permitir_split_no_train:
        raise ValueError(
            "trazar_cache solo acepta split='train' por defecto; "
            "pasa permitir_split_no_train=True para otro split"
        )
    if limite is not None and limite < 0:
        raise ValueError("limite debe ser no negativo o None")
    if motor_factory is None:
        if overlay is not None:
            motor_factory = lambda: motor_con_overlay(overlay)
        else:
            motor_factory = crear_motor_prueba
    fingerprint: Any = dict(overlay) if overlay is not None else "visor_base"

    cache_dir = Path(cache_root) / cache_id / split
    out_dir = Path(salida_dir) / "tracks" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(salida_dir) / "manifest.jsonl"

    entries: list[dict[str, Any]] = []
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        for path in sorted(cache_dir.rglob("*.jsonl")):
            if limite is not None and len(entries) >= limite:
                break
            header, frames = _read_event_cache(
                path, cache_id=cache_id, split=split
            )
            event_id = str(header["event_id"])
            target = out_dir / f"{event_id}.jsonl"
            n_frames = 0
            n_records = 0
            predicted_fall = False
            predicted_fall_primario = False
            first_ts = last_ts = None
            with target.open("w", encoding="utf-8") as trace_file:
                for record in trazar_evento(header, frames, motor_factory):
                    trace_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    n_records += 1
                    if record["record_kind"] == "frame":
                        n_frames += 1
                        if record.get("fall_primario_evento"):
                            predicted_fall_primario = True
                        if first_ts is None:
                            first_ts = record["timestamp_ns"]
                        last_ts = record["timestamp_ns"]
                    elif record.get("fall_event_ns") is not None:
                        predicted_fall = True
            entry = {
                "event_id": event_id,
                "label": str(header.get("label") or ""),
                "dataset": str(header.get("dataset") or "unknown"),
                "split": split,
                "n_frames": n_frames,
                "n_records": n_records,
                "predicted_fall": predicted_fall,
                "predicted_fall_primario": predicted_fall_primario,
                "first_timestamp_ns": first_ts,
                "last_timestamp_ns": last_ts,
                "settings_fingerprint": fingerprint,
                "cache_id": cache_id,
            }
            manifest_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            entries.append(entry)
    return entries
