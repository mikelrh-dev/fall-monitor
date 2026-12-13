import json
import tempfile
import unittest
from pathlib import Path

from fallmonitor.experimentacion.prediction_cache import write_prediction_event


class PredictionCacheWriterTest(unittest.TestCase):
    def test_persists_frames_with_no_detections_and_preserves_every_detection(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            event = {
                "event_id": "event-1",
                "dataset": "sample",
                "subject": "person-1",
                "group": "group-1",
                "split": "train",
                "label": "fall",
            }
            detection = {
                "bbox_xyxy": [1.0, 2.0, 3.0, 4.0],
                "confidence": 0.9,
                "keypoints": [[float(index), float(index + 1), 0.8] for index in range(17)],
            }
            result = write_prediction_event(
                cache_root=Path(temporary_directory),
                cache_id="cache-id",
                event=event,
                source_sha256="a" * 64,
                settings={"imgsz": 1280, "sample_fps": 8.0},
                frames=[
                    (0, 0, ()),
                    (3, 125_000_000, (detection,)),
                ],
            )

            self.assertEqual(result["frame_count"], 2)
            path = (
                Path(temporary_directory)
                / "cache-id"
                / "train"
                / "sample"
                / "group-1"
                / "event-1.jsonl"
            )
            header, no_detection, with_detection, footer = [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(header["type"], "header")
            self.assertEqual(no_detection["timestamp_ns"], 0)
            self.assertEqual(no_detection["detections"], [])
            self.assertEqual(with_detection["frame_index"], 3)
            self.assertEqual(with_detection["detections"][0]["keypoints"], detection["keypoints"])
            self.assertEqual(footer, {"type": "complete", "frame_count": 2})

    def test_completed_cache_is_reused_and_mismatched_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            kwargs = {
                "cache_root": Path(temporary_directory),
                "cache_id": "cache-id",
                "event": {
                    "event_id": "event-2",
                    "dataset": "sample",
                    "subject": "person-2",
                    "group": "group-2",
                    "split": "val",
                    "label": "not_fallen",
                },
                "source_sha256": "b" * 64,
                "settings": {"imgsz": 1280},
                "frames": [(0, 0, ())],
            }

            first = write_prediction_event(**kwargs)
            second = write_prediction_event(**kwargs)

            self.assertFalse(first["reused"])
            self.assertTrue(second["reused"])
            with self.assertRaises(ValueError):
                write_prediction_event(
                    **{**kwargs, "source_sha256": "c" * 64}
                )

    def test_refuses_non_monotonic_frame_indexes_or_timestamps(self):
        frame_sequences = {
            "frame indexes": [(2, 125_000_000, ()), (1, 250_000_000, ())],
            "timestamps": [(1, 250_000_000, ()), (2, 125_000_000, ())],
        }
        for ordering, frames in frame_sequences.items():
            with self.subTest(ordering=ordering):
                with tempfile.TemporaryDirectory() as temporary_directory:
                    event = {
                        "event_id": "event-4",
                        "dataset": "sample",
                        "subject": "person-4",
                        "group": "group-4",
                        "split": "train",
                        "label": "not_fallen",
                    }

                    with self.assertRaisesRegex(
                        ValueError, "índice y timestamp deben ser estrictamente crecientes"
                    ):
                        write_prediction_event(
                            cache_root=Path(temporary_directory),
                            cache_id="cache-id",
                            event=event,
                            source_sha256="e" * 64,
                            settings={"imgsz": 1280, "sample_fps": 8.0},
                            frames=frames,
                        )

                    event_cache = (
                        Path(temporary_directory)
                        / "cache-id"
                        / "train"
                        / "sample"
                        / "group-4"
                        / "event-4.jsonl"
                    )
                    self.assertFalse(event_cache.exists())

    def test_resumes_partial_cache_without_duplicate_frames(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            cache_root = Path(temporary_directory)
            event = {
                "event_id": "event-resume",
                "dataset": "sample",
                "subject": "person-resume",
                "group": "group-resume",
                "split": "train",
                "label": "not_fallen",
            }
            kwargs = {
                "cache_root": cache_root,
                "cache_id": "cache-id",
                "event": event,
                "source_sha256": "f" * 64,
                "settings": {"imgsz": 1280, "sample_fps": 8.0},
            }

            def interrupted_frames():
                yield 0, 0, ()
                yield 1, 126_000_000, ()
                raise RuntimeError("synthetic interruption")

            with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
                write_prediction_event(**kwargs, frames=interrupted_frames())

            partial_path = (
                cache_root
                / "cache-id"
                / "train"
                / "sample"
                / "group-resume"
                / "event-resume.jsonl.partial"
            )
            self.assertTrue(partial_path.is_file())

            result = write_prediction_event(
                **kwargs,
                frames=[
                    (0, 0, ()),
                    (1, 126_000_000, ()),
                    (2, 251_000_000, ()),
                ],
            )

            self.assertEqual(result["frame_count"], 3)
            self.assertFalse(result["reused"])
            cache_path = partial_path.with_suffix("")
            self.assertTrue(cache_path.is_file())
            self.assertFalse(partial_path.exists())
            cached_records = [
                json.loads(line)
                for line in cache_path.read_text(encoding="utf-8").splitlines()
            ]
            cached_frames = [
                record for record in cached_records if record["type"] == "frame"
            ]
            self.assertEqual(
                [record["frame_index"] for record in cached_frames], [0, 1, 2]
            )
            self.assertEqual(
                [record["timestamp_ns"] for record in cached_frames],
                [0, 126_000_000, 251_000_000],
            )

    def test_refuses_reserved_splits(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            event = {
                "event_id": "event-3",
                "dataset": "sample",
                "subject": "person-3",
                "group": "group-3",
                "split": "test",
            }

            with self.assertRaises(ValueError):
                write_prediction_event(
                    cache_root=Path(temporary_directory),
                    cache_id="cache-id",
                    event=event,
                    source_sha256="d" * 64,
                    settings={},
                    frames=[],
                )


if __name__ == "__main__":
    unittest.main()
