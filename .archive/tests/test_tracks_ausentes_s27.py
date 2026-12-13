"""S27/F1 (S-A): instrumentación de tracks ausentes sin cambio de decisión.

Cubre tres capas: snapshot de solo lectura del candidato en el detector,
transporte acotado por frame en el motor sombra (expiración y ausencia con
track vivo) y fila ``absent_track`` del glue de trazas.
"""

import copy
import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import (
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
)
from fallmonitor.reglas.evento_caida import (
    CandidateTrace,
    FallDetector,
    FallStatus,
    MotionSample,
)
from fallmonitor.reglas.motor_sombra import ShadowRuleEngine
from experiments.s25_motor.trazar_cache_tracks import (
    configuracion_con_overlay,
    trazar_evento,
)

MAX_GAP_NS = 750_000_000


def sample(
    event_ns,
    posture,
    *,
    hip_y=100.0,
    shoulder_y=50.0,
    trunk_angle_deg=10.0,
    person_height_px=100.0,
    torso_length_px=60.0,
    session_id="session-a",
):
    return MotionSample(
        event_ns=event_ns,
        session_id=session_id,
        posture=posture,
        hip_y=hip_y,
        shoulder_y=shoulder_y,
        trunk_angle_deg=trunk_angle_deg,
        person_height_px=person_height_px,
        torso_length_px=torso_length_px,
    )


def _detection(points, bbox):
    return Detection(
        bbox=bbox,
        confidence=0.9,
        keypoints=tuple(Keypoint(*point) for point in points),
    )


def standing_detection():
    points = [(100.0, 100.0, 0.9) for _ in range(17)]
    points[5] = (80.0, 50.0, 0.9)
    points[6] = (100.0, 50.0, 0.9)
    points[11] = (80.0, 200.0, 0.9)
    points[12] = (100.0, 200.0, 0.9)
    points[13] = (82.0, 300.0, 0.9)
    points[14] = (102.0, 300.0, 0.9)
    points[15] = (84.0, 390.0, 0.9)
    points[16] = (104.0, 390.0, 0.9)
    return _detection(points, (0.0, 0.0, 180.0, 400.0))


def lying_detection():
    points = [(100.0, 300.0, 0.9) for _ in range(17)]
    points[5] = (20.0, 300.0, 0.9)
    points[6] = (40.0, 300.0, 0.9)
    points[11] = (140.0, 350.0, 0.9)
    points[12] = (160.0, 350.0, 0.9)
    points[13] = (150.0, 380.0, 0.9)
    points[14] = (170.0, 380.0, 0.9)
    points[15] = (160.0, 400.0, 0.9)
    points[16] = (180.0, 400.0, 0.9)
    return _detection(points, (0.0, 0.0, 200.0, 120.0))


def _settings(
    *,
    max_gap_ns=MAX_GAP_NS,
    pose_gap_tolerance_ns=0,
    candidate_timeout_ns=4_000_000_000,
):
    return ShadowRuleSettings(
        posture=PostureRuleSettings(
            keypoint_confidence_threshold=0.15,
            lying_trunk_min_deg=25.0,
            lying_bbox_aspect_min=0.8,
        ),
        tracking=TrackingRuleSettings(
            multi_track_enabled=True,
            multi_track_min_hits=2,
            max_gap_ns=max_gap_ns,
            pose_eligibility_enabled=False,
        ),
        stabilization=StabilizationRuleSettings(
            confirmation_ns=125_000_000,
            max_gap_ns=max_gap_ns,
        ),
        fall=FallRuleSettings(
            min_motion_window_ns=100_000_000,
            pose_gap_tolerance_ns=pose_gap_tolerance_ns,
            candidate_timeout_ns=candidate_timeout_ns,
            lying_confirmation_ns=62_500_000,
            require_posture_cue=False,
            motion_activation_mode="single_vertical_cue",
        ),
    )


def _activate_candidate(engine):
    """Drive one track to a CANDIDATE state and return its track_id."""
    standing = standing_detection()
    engine.update([standing], event_ns=0, session_id="clip")
    engine.update([standing], event_ns=125_000_000, session_id="clip")
    activation = engine.update(
        [lying_detection()], event_ns=250_000_000, session_id="clip"
    )
    track = activation.tracks[0]
    assert track.fall.status is FallStatus.CANDIDATE, track.fall
    return track.track_id, track.fall.candidate_trace


class CandidateTraceSnapshotTest(unittest.TestCase):
    def test_snapshot_repetido_no_altera_updates_posteriores(self):
        control = FallDetector(pose_gap_tolerance_ns=300_000_000)
        probe = FallDetector(pose_gap_tolerance_ns=300_000_000)
        lying = dict(
            hip_y=160.0,
            shoulder_y=150.0,
            trunk_angle_deg=85.0,
            person_height_px=80.0,
            torso_length_px=130.0,
        )
        steps = [
            ("update", sample(1_000_000_000, Posture.STANDING)),
            ("update", sample(1_300_000_000, Posture.LYING, **lying)),
            ("snapshot", 1_400_000_000),
            ("missing", 1_450_000_000),
            ("snapshot", 1_500_000_000),
            ("update", sample(1_550_000_000, Posture.LYING, **lying)),
            ("missing", 1_600_000_000),
            ("update", sample(1_750_000_000, Posture.LYING, **lying)),
            ("snapshot", 1_800_000_000),
            ("update", sample(1_900_000_000, Posture.LYING, **lying)),
        ]

        def outcome(update):
            if update is None:
                return None
            return (
                update.status,
                update.reason,
                update.event,
                update.candidate_trace,
            )

        for kind, payload in steps:
            if kind == "update":
                expected = outcome(control.update(payload))
                observed = outcome(probe.update(payload))
            elif kind == "missing":
                expected = outcome(
                    control.observe_missing(
                        event_ns=payload, session_id="session-a"
                    )
                )
                observed = outcome(
                    probe.observe_missing(
                        event_ns=payload, session_id="session-a"
                    )
                )
            else:
                before = copy.deepcopy(probe.__dict__)
                first = probe.candidate_trace_snapshot(payload, "ausente")
                second = probe.candidate_trace_snapshot(payload, "ausente")
                self.assertEqual(first, second)
                self.assertEqual(before, probe.__dict__)
                self.assertIsInstance(first, CandidateTrace)
                self.assertEqual(first.candidate_outcome, "ausente")
                continue
            self.assertEqual(observed, expected, (kind, payload))

        # After the snapshots the probe still confirms like the control.
        self.assertIs(probe._latched, control._latched)

    def test_snapshot_sin_candidato_devuelve_none(self):
        detector = FallDetector()

        self.assertIsNone(detector.candidate_trace_snapshot(0, "ausente"))


class AbsentCandidatesEngineTest(unittest.TestCase):
    def test_expiracion_emite_un_unico_snapshot_antes_de_borrar_contexto(self):
        engine = ShadowRuleEngine(settings=_settings())
        track_id, activation_trace = _activate_candidate(engine)
        self.assertEqual(activation_trace.onset_ns, 125_000_000)

        expiry_rows = []
        for event_ns in range(375_000_000, 1_376_000_000, 125_000_000):
            update = engine.update([], event_ns=event_ns, session_id="clip")
            for absent in update.absent_candidates:
                self.assertEqual(absent.track_id, track_id)
                if absent.trace.candidate_outcome == "track_expirado":
                    expiry_rows.append((event_ns, absent))

        self.assertEqual(len(expiry_rows), 1)
        event_ns, absent = expiry_rows[0]
        self.assertGreater(event_ns, 250_000_000 + MAX_GAP_NS)
        self.assertEqual(absent.trace.onset_ns, 125_000_000)
        self.assertEqual(absent.trace.candidate_start_ns, 250_000_000)
        self.assertEqual(absent.trace.activation_source, "single_vertical_cue")
        self.assertEqual(engine._track_contexts, {})

    def test_track_vivo_ausente_emite_una_fila_por_frame_sin_acumular(self):
        engine = ShadowRuleEngine(
            settings=_settings(
                max_gap_ns=5_000_000_000,
                pose_gap_tolerance_ns=2_500_000_000,
            )
        )
        track_id, _ = _activate_candidate(engine)
        sizes_before = {
            key: len(value)
            for key, value in engine.__dict__.items()
            if hasattr(value, "__len__") and not isinstance(value, str)
        }

        lengths = []
        for step in range(1, 21):
            update = engine.update(
                [], event_ns=250_000_000 + step * 125_000_000, session_id="clip"
            )
            lengths.append(len(update.absent_candidates))
            self.assertLessEqual(len(update.absent_candidates), 1)
            for absent in update.absent_candidates:
                self.assertEqual(absent.track_id, track_id)
                self.assertEqual(absent.trace.candidate_outcome, "track_ausente")

        self.assertEqual(lengths, [1] * 20)
        sizes_after = {
            key: len(value)
            for key, value in engine.__dict__.items()
            if hasattr(value, "__len__") and not isinstance(value, str)
        }
        self.assertEqual(sizes_before, sizes_after)
        self.assertEqual(len(engine._track_contexts), 1)


def _header(event_id="ev_test", label="fall", dataset="synthetic"):
    return {
        "type": "header",
        "event_id": event_id,
        "dataset": dataset,
        "label": label,
        "split": "train",
    }


def _frame(timestamp_ns, detections, frame_index):
    return {
        "type": "frame",
        "event_id": "ev_test",
        "split": "train",
        "timestamp_ns": timestamp_ns,
        "frame_index": frame_index,
        "detections": detections,
    }


def _detection_record(detection):
    return {
        "bbox_xyxy": list(detection.bbox),
        "confidence": detection.confidence,
        "keypoints": [
            [kp.x, kp.y, kp.confidence] for kp in detection.keypoints
        ],
    }


class _MotorSinAusentes(ShadowRuleEngine):
    """Control identico con el campo aditivo de ausentes vaciado."""

    def update(self, detections, *, event_ns, session_id):
        return replace(
            super().update(detections, event_ns=event_ns, session_id=session_id),
            absent_candidates=(),
        )


class GlueAbsentTrackRowTest(unittest.TestCase):
    def test_expiracion_emite_fila_absent_track_sin_tocar_las_demas(self):
        standing = _detection_record(standing_detection())
        lying = _detection_record(lying_detection())
        frames = [
            _frame(0, [standing], 0),
            _frame(125_000_000, [standing], 1),
            _frame(250_000_000, [lying], 2),
        ] + [
            _frame(250_000_000 + step, [], 3 + index)
            for index, step in enumerate(
                range(125_000_000, 1_126_000_000, 125_000_000)
            )
        ]
        records = list(trazar_evento(_header(), frames))
        control = list(
            trazar_evento(
                _header(),
                frames,
                lambda: _MotorSinAusentes(
                    settings=configuracion_con_overlay({})
                ),
            )
        )

        absent_rows = [
            record
            for record in records
            if record["record_kind"] == "absent_track"
        ]
        expiry_rows = [
            record
            for record in absent_rows
            if record["fall_candidate_trace"]["candidate_outcome"]
            == "track_expirado"
        ]
        self.assertEqual(len(expiry_rows), 1)
        expiry = expiry_rows[0]
        self.assertEqual(expiry["event_id"], "ev_test")
        self.assertEqual(expiry["timestamp_ns"], 1_125_000_000)
        self.assertEqual(
            expiry["fall_candidate_trace"]["candidate_start_ns"], 250_000_000
        )
        self.assertEqual(
            expiry["fall_candidate_trace"]["onset_ns"], 125_000_000
        )
        track_ids = {
            record["track_id"]
            for record in records
            if record["record_kind"] == "track"
        }
        self.assertEqual({expiry["track_id"]}, track_ids)
        # Las filas frame/track existentes no cambian: mismo contenido sin
        # el campo aditivo de ausentes.
        self.assertEqual(
            [r for r in records if r["record_kind"] != "absent_track"],
            control,
        )


if __name__ == "__main__":
    unittest.main()
