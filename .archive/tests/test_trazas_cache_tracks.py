"""Tests for the experimental cache->tracks trace glue (S25/T38, O1).

Synthetic in-memory cache records plus the real visor motor: no YOLO,
no dataset files.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fallmonitor.reglas.configuracion import load_shadow_rule_settings
from motor_prueba import CONFIG_PATH as VISOR_CONFIG_PATH
from motor_prueba import crear_motor_prueba

from experiments.s25_motor.trazar_cache_tracks import (
    configuracion_con_overlay,
    motor_con_overlay,
    trazar_cache,
    trazar_evento,
)


def _keypoints(confidence=0.9):
    points = [(90.0, 100.0, confidence) for _ in range(17)]
    points[5] = (80.0, 50.0, confidence)
    points[6] = (100.0, 50.0, confidence)
    points[11] = (80.0, 200.0, confidence)
    points[12] = (100.0, 200.0, confidence)
    points[13] = (82.0, 300.0, confidence)
    points[14] = (102.0, 300.0, confidence)
    points[15] = (84.0, 390.0, confidence)
    points[16] = (104.0, 390.0, confidence)
    return [list(point) for point in points]


def _detection_record(bbox=(0.0, 0.0, 180.0, 400.0), confidence=0.9, kpt_confidence=0.9):
    return {
        "bbox_xyxy": list(bbox),
        "confidence": confidence,
        "keypoints": _keypoints(kpt_confidence),
    }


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


def _frames_por_kind(records):
    return [r for r in records if r["record_kind"] == "frame"], [
        r for r in records if r["record_kind"] == "track"
    ]


class TrazarEventoTest(unittest.TestCase):
    def test_frame_sin_detecciones_y_frame_siguiente_con_track(self):
        frames = [
            _frame(0, [], 0),
            _frame(125_000_000, [_detection_record()], 1),
            _frame(250_000_000, [_detection_record()], 2),
        ]
        records = list(trazar_evento(_header(), frames, crear_motor_prueba))
        frame_rows, track_rows = _frames_por_kind(records)

        self.assertEqual(len(frame_rows), 3)
        self.assertTrue(frame_rows[0]["tracks_empty"])
        self.assertEqual(frame_rows[0]["empty_reason"], "sin_deteccion")
        self.assertEqual(frame_rows[0]["n_detections_raw"], 0)
        self.assertEqual(frame_rows[0]["n_tracks_present"], 0)
        self.assertEqual(
            [r for r in track_rows if r["frame_position"] == 0], []
        )
        self.assertFalse(frame_rows[1]["tracks_empty"])
        self.assertIsNone(frame_rows[1]["empty_reason"])
        self.assertFalse(frame_rows[1]["fall_primario_evento"])
        self.assertIsInstance(frame_rows[1]["fall_primario_status"], str)
        self.assertIsInstance(frame_rows[1]["fall_primario_reason"], str)
        self.assertEqual(frame_rows[1]["n_detections_raw"], 1)
        self.assertEqual(frame_rows[1]["n_tracks_present"], 1)
        self.assertEqual(len([r for r in track_rows if r["frame_position"] == 1]), 1)
        # Frame row precedes its track rows (chronological interleaving).
        kinds = [r["record_kind"] for r in records]
        self.assertEqual(kinds, ["frame", "frame", "track", "frame", "track"])

    def test_track_desaparece_y_reaparece_sin_filas_fabricadas(self):
        det = _detection_record()
        frames = [
            _frame(0, [det], 0),
            _frame(125_000_000, [det], 1),
            _frame(250_000_000, [], 2),
            _frame(375_000_000, [], 3),
            _frame(500_000_000, [], 4),
            _frame(625_000_000, [det], 5),
        ]
        records = list(trazar_evento(_header(), frames, crear_motor_prueba))
        frame_rows, track_rows = _frames_por_kind(records)

        present_positions = sorted(r["frame_position"] for r in track_rows)
        self.assertEqual(present_positions, [0, 1, 5])
        # The real multi tracker keeps the track across a brief gap
        # (< max_gap_ns = 750 ms of the visor config): same track_id.
        self.assertEqual(len({r["track_id"] for r in track_rows}), 1)
        reappeared = [r for r in track_rows if r["frame_position"] == 5][0]
        # Glue-derived fields are explicitly prefixed and reflect the gap:
        # last seen at 125 ms, reappears at 625 ms => dt = 500 ms, 4 frames.
        self.assertEqual(reappeared["glue_dt_since_track_last_seen_ns"], 500_000_000)
        self.assertEqual(reappeared["glue_frames_since_track_seen"], 4)
        self.assertEqual(reappeared["glue_track_age_ns"], 625_000_000)
        # Absent frames are explicit gaps, with no fabricated track rows.
        for position in (2, 3, 4):
            row = frame_rows[position]
            self.assertTrue(row["tracks_empty"])
            self.assertEqual(row["n_tracks_present"], 0)

    def test_orden_timestamps_y_aislamiento_entre_eventos(self):
        frames_a = [
            _frame(1_000_000_000 + i * 125_000_000, [_detection_record()], i)
            for i in range(3)
        ]
        records_a = list(trazar_evento(_header("ev_a"), frames_a, crear_motor_prueba))
        header_b = _header("ev_b", label="not_fallen")
        frames_b = [
            _frame(i * 125_000_000, [_detection_record()], i) for i in range(2)
        ]
        # Event B starts at smaller timestamps: a fresh engine per event
        # must not error or leak rows from A.
        records_b = list(trazar_evento(header_b, frames_b, crear_motor_prueba))

        self.assertEqual(
            [r["timestamp_ns"] for r in records_a if r["record_kind"] == "frame"],
            [f["timestamp_ns"] for f in frames_a],
        )
        self.assertTrue(all(r["event_id"] == "ev_a" for r in records_a))
        self.assertTrue(all(r["event_id"] == "ev_b" for r in records_b))
        self.assertEqual(len([r for r in records_b if r["record_kind"] == "track"]), 2)

    def test_regresion_de_timestamp_se_delega_al_motor_sin_reordenar(self):
        det = _detection_record()
        frames = [
            _frame(0, [det], 0),
            _frame(125_000_000, [det], 1),
            _frame(50_000_000, [det], 2),
            _frame(250_000_000, [det], 3),
        ]
        records = list(trazar_evento(_header(), frames, crear_motor_prueba))
        frame_rows, _ = _frames_por_kind(records)

        self.assertEqual(
            [r["timestamp_ns"] for r in frame_rows],
            [0, 125_000_000, 50_000_000, 250_000_000],
        )
        # The multi tracker resets on a non-monotonic timestamp: that
        # frame comes back empty instead of being silently sorted away.
        self.assertTrue(frame_rows[2]["tracks_empty"])

    def test_candidate_trace_dict_helper_y_claves_en_filas(self):
        from fallmonitor.reglas.evento_caida import CandidateTrace
        from experiments.s25_motor.trazar_cache_tracks import (
            _candidate_trace_dict,
        )

        trace = CandidateTrace(
            activation_source="paired_vertical",
            onset_ns=1_000_000_000,
            candidate_start_ns=1_250_000_000,
            descent_ratio=0.4,
            descent_fired=True,
            candidate_outcome="activado",
        )
        converted = _candidate_trace_dict(trace)
        self.assertEqual(converted["activation_source"], "paired_vertical")
        self.assertEqual(converted["onset_ns"], 1_000_000_000)
        self.assertEqual(converted["candidate_start_ns"], 1_250_000_000)
        self.assertEqual(converted["descent_ratio"], 0.4)
        self.assertTrue(converted["descent_fired"])
        self.assertEqual(converted["candidate_outcome"], "activado")
        self.assertIsNone(converted["shoulder_speed_ratio"])
        self.assertIsNone(_candidate_trace_dict(None))

        frames = [
            _frame(0, [_detection_record()], 0),
            _frame(125_000_000, [_detection_record()], 1),
        ]
        records = list(trazar_evento(_header(), frames, crear_motor_prueba))
        for record in records:
            # Standing synthetic frames carry no candidate trace, but the
            # passthrough keys must always be present and JSON-safe.
            if record["record_kind"] == "frame":
                self.assertIn("fall_primario_candidate_trace", record)
                self.assertIsNone(record["fall_primario_candidate_trace"])
            else:
                self.assertIn("fall_candidate_trace", record)
                self.assertIsNone(record["fall_candidate_trace"])
            json.dumps(record)

    def test_geometria_verbatim_y_nulos_sin_evidencia(self):
        low = _detection_record(kpt_confidence=0.05)
        frames = [_frame(0, [_detection_record()], 0), _frame(125_000_000, [low], 1)]
        records = list(trazar_evento(_header(), frames, crear_motor_prueba))
        _, track_rows = _frames_por_kind(records)

        first = [r for r in track_rows if r["frame_position"] == 0][0]
        self.assertEqual(first["bbox"], [0.0, 0.0, 180.0, 400.0])
        self.assertEqual(first["confidence"], 0.9)
        self.assertEqual(len(first["keypoints"]), 17)
        geometry = first["geometry"]
        self.assertEqual(geometry["left"]["shoulder"], [80.0, 50.0])
        self.assertEqual(geometry["left"]["hip"], [80.0, 200.0])
        self.assertIsNotNone(geometry["left"]["trunk_angle_deg"])
        self.assertEqual(geometry["bbox_height_px"], 400.0)

        second = [r for r in track_rows if r["frame_position"] == 1][0]
        low_geometry = second["geometry"]
        self.assertIsNone(low_geometry["left"]["shoulder"])
        self.assertIsNone(low_geometry["left"]["trunk_angle_deg"])
        self.assertIsNone(low_geometry["right"]["knee_angle_deg"])
        # Box-derived measurements survive even without usable keypoints.
        self.assertEqual(low_geometry["bbox_height_px"], 400.0)


class OverlayTest(unittest.TestCase):
    def test_overlay_cambia_solo_el_campo_indicado(self):
        base = configuracion_con_overlay({})
        overlay = configuracion_con_overlay(
            {"fall": {"lying_confirmation_ns": 31_000_000}}
        )

        self.assertEqual(overlay.fall.lying_confirmation_ns, 31_000_000)
        self.assertEqual(base.fall.lying_confirmation_ns, 62_500_000)
        self.assertEqual(overlay.posture, base.posture)
        self.assertEqual(overlay.tracking, base.tracking)
        self.assertEqual(overlay.stabilization, base.stabilization)
        self.assertEqual(overlay.posture.keypoint_confidence_threshold, 0.15)
        # S26 Wave 4: the visor adopted C2 (trunk 25), snapshot keeps BASE.
        self.assertEqual(overlay.posture.lying_trunk_min_deg, 25.0)

        engine = motor_con_overlay({"fall": {"lying_confirmation_ns": 31_000_000}})
        self.assertEqual(engine._settings, overlay)

    def test_overlay_campo_o_seccion_desconocida_lanza(self):
        with self.assertRaises(ValueError):
            configuracion_con_overlay({"fall": {"campo_que_no_existe": 1}})
        with self.assertRaises(ValueError):
            configuracion_con_overlay({"seccion_que_no_existe": {}})

    def test_factory_base_iguala_la_configuracion_del_visor(self):
        visor = load_shadow_rule_settings(VISOR_CONFIG_PATH)
        base = configuracion_con_overlay({})

        self.assertEqual(base, visor)
        self.assertEqual(base.posture.keypoint_confidence_threshold, 0.15)
        # S26 Wave 4: the visor adopted C2 (trunk 25), snapshot keeps BASE.
        self.assertEqual(base.posture.lying_trunk_min_deg, 25.0)
        self.assertEqual(base.tracking.max_gap_ns, 750_000_000)
        self.assertTrue(base.tracking.multi_track_enabled)
        self.assertEqual(base.fall.lying_confirmation_ns, 62_500_000)
        self.assertEqual(base.stabilization.confirmation_ns, 125_000_000)
        self.assertEqual(crear_motor_prueba()._settings, visor)


class TrazarCacheTest(unittest.TestCase):
    def _write_cache(self, cache_root):
        cache_id = "abc123"
        split_dir = cache_root / cache_id / "train"
        split_dir.mkdir(parents=True)
        header = _header("ev_cache")
        header.update({"type": "header", "cache_id": cache_id})
        frames = [
            _frame(0, [], 0),
            _frame(125_000_000, [_detection_record()], 1),
        ]
        for frame in frames:
            frame["split"] = "train"
        footer = {"type": "complete", "frame_count": len(frames)}
        lines = [header, *frames, footer]
        (split_dir / "ev_cache.jsonl").write_text(
            "\n".join(json.dumps(line) for line in lines) + "\n",
            encoding="utf-8",
        )
        return cache_id

    def test_rechaza_split_distinto_de_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                trazar_cache(
                    Path(tmp) / "cache",
                    "abc123",
                    "val",
                    Path(tmp) / "salida",
                )

    def test_escribe_trazas_y_manifiesto(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp) / "cache_root"
            cache_id = self._write_cache(cache_root)
            salida = Path(tmp) / "salida"

            manifest = trazar_cache(cache_root, cache_id, "train", salida, limite=1)

            self.assertEqual(len(manifest), 1)
            entry = manifest[0]
            self.assertEqual(entry["event_id"], "ev_cache")
            self.assertEqual(entry["split"], "train")
            self.assertEqual(entry["n_frames"], 2)
            self.assertEqual(entry["settings_fingerprint"], "visor_base")
            self.assertFalse(entry["predicted_fall"])
            self.assertFalse(entry["predicted_fall_primario"])
            trace_path = salida / "tracks" / "train" / "ev_cache.jsonl"
            self.assertTrue(trace_path.is_file())
            rows = [
                json.loads(line)
                for line in trace_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(entry["n_records"], len(rows))
            self.assertEqual(
                [r["record_kind"] for r in rows], ["frame", "frame", "track"]
            )
            manifest_lines = (salida / "manifest.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(manifest_lines), 1)
            self.assertEqual(json.loads(manifest_lines[0])["event_id"], "ev_cache")


if __name__ == "__main__":
    unittest.main()
