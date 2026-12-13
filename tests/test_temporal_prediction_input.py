import contextlib
import io
import json
import csv
import tempfile
import unittest
from pathlib import Path

from scripts.cache_video_predictions import _events_for_extracted_dataset, _predict_frames
from scripts.evaluar_reglas_cacheadas import (
    _expected_event_ids_for_cache,
    main as evaluate_cached_rules,
)
from fallmonitor.experimentacion.prediction_cache import write_prediction_event
from fallmonitor.experimentacion.predicciones import InferenceSettings, sampled_frames


class ExtractedPredictionInputTest(unittest.TestCase):
    def test_batch_inference_keeps_frame_index_timestamp_and_tail_order(self):
        class Adapter:
            def __init__(self):
                self.batch_sizes = []

            def detect_batch(self, packets, **options):
                self.batch_sizes.append(len(packets))
                return [(packet.frame_id,) for packet in packets]

        source_frames = iter(
            [
                (4, 501_000_000, object()),
                (5, 626_000_000, object()),
                (7, 875_000_000, object()),
            ]
        )
        adapter = Adapter()
        settings = InferenceSettings(
            weights_sha256="a" * 64,
            input_mode="extracted-images",
            temporal_dataset_id="dataset-id",
            batch_size=2,
        )

        predictions = list(
            _predict_frames(
                event={"source_type": "image_sequence"},
                source_frames=source_frames,
                adapter=adapter,
                settings=settings,
            )
        )

        self.assertEqual(adapter.batch_sizes, [2, 1])
        self.assertEqual(
            [(index, timestamp, detections) for index, timestamp, detections in predictions],
            [
                (4, 501_000_000, (4,)),
                (5, 626_000_000, (5,)),
                (7, 875_000_000, (7,)),
            ],
        )

    def test_honors_manifest_exclusion_without_rewriting_event_assignments(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            temporal_dataset_id = "dataset-id"
            directory = root / temporal_dataset_id
            directory.mkdir()
            document = {
                "schema_version": 1,
                "dataset_id": temporal_dataset_id,
                "dataset_kind": "full",
                "settings": {"sample_fps": 8.0, "jpeg_quality": 95},
                "included_events": [
                    {
                        "event_id": "included",
                        "dataset": "sample",
                        "subject": "person-1",
                        "group": "group-1",
                        "split": "train",
                        "label": "fall",
                    }
                ],
                "exclusions": [
                    {
                        "event_id": "urfall__adl-37",
                        "reason": "No reliable original timestamps are available.",
                    }
                ],
            }
            (directory / "dataset_manifest.json").write_text(
                json.dumps(document), encoding="utf-8"
            )
            events = [
                {
                    "event_id": "included",
                    "dataset": "sample",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "train",
                    "label": "fall",
                },
                {
                    "event_id": "urfall__adl-37",
                    "dataset": "urfall",
                    "subject": "adl",
                    "group": "adl",
                    "split": "val",
                    "label": "not_fallen",
                },
            ]

            selected = _events_for_extracted_dataset(
                events,
                temporal_dataset_root=root,
                temporal_dataset_id=temporal_dataset_id,
            )

            self.assertEqual([event["event_id"] for event in selected], ["included"])
            self.assertEqual(len(events), 2)

    def test_refuses_a_limited_pilot_as_full_inference_input(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            temporal_dataset_id = "pilot-id"
            directory = root / temporal_dataset_id
            directory.mkdir()
            (directory / "dataset_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dataset_id": temporal_dataset_id,
                        "dataset_kind": "pilot",
                        "included_events": [],
                        "exclusions": [],
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "extracción completa"):
                _events_for_extracted_dataset(
                    [],
                    temporal_dataset_root=root,
                    temporal_dataset_id=temporal_dataset_id,
                )

    def test_evaluator_applies_documented_exclusion_to_expected_event_coverage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            temporal_dataset_id = "dataset-id"
            dataset_directory = root / "temporal" / temporal_dataset_id
            dataset_directory.mkdir(parents=True)
            (dataset_directory / "dataset_manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "dataset_id": temporal_dataset_id,
                        "dataset_kind": "full",
                        "included_events": [
                            {
                                "event_id": "included",
                                "split": "train",
                            }
                        ],
                        "exclusions": [
                            {
                                "event_id": "excluded",
                                "reason": "timestamps unavailable",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            manifest_path = root / "events.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as source:
                writer = csv.DictWriter(source, fieldnames=["event_id", "split"])
                writer.writeheader()
                writer.writerow({"event_id": "included", "split": "train"})
                writer.writerow({"event_id": "excluded", "split": "val"})
            settings = {
                "input_mode": "extracted-images",
                "temporal_dataset_id": temporal_dataset_id,
            }

            expected_train = _expected_event_ids_for_cache(
                manifest_path=manifest_path,
                split="train",
                cache_settings=settings,
                temporal_dataset_root=root / "temporal",
            )
            expected_val = _expected_event_ids_for_cache(
                manifest_path=manifest_path,
                split="val",
                cache_settings=settings,
                temporal_dataset_root=root / "temporal",
            )

            self.assertEqual(expected_train, {"included"})
            self.assertEqual(expected_val, set())

    def test_synthetic_train_cache_replays_irregular_8fps_and_missing_detections(self):
        detection = {
            "bbox_xyxy": [0.0, 0.0, 100.0, 200.0],
            "confidence": 0.9,
            "keypoints": [
                [float(index), float(index), 0.9] for index in range(17)
            ],
        }
        observed_frames = [
            (0, 0, (detection,)),
            (1, 126_000_000, (detection,)),
            (2, 251_000_000, (detection,)),
            (3, 378_000_000, ()),
            (4, 501_000_000, ()),
            (5, 626_000_000, ()),
            (6, 752_000_000, ()),
            (7, 875_000_000, ()),
            (8, 1_001_000_000, ()),
        ]
        selected_frames = list(sampled_frames(observed_frames, sample_fps=8.0))

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest_path = root / "train.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as source:
                writer = csv.DictWriter(source, fieldnames=["event_id", "split"])
                writer.writeheader()
                writer.writerow({"event_id": "synthetic-train", "split": "train"})

            settings = {
                "weights_sha256": "a" * 64,
                "sample_fps": 8.0,
                "input_mode": "direct-video",
            }
            cache_id = "synthetic-cache"
            write_prediction_event(
                cache_root=root / "cache",
                cache_id=cache_id,
                event={
                    "event_id": "synthetic-train",
                    "dataset": "synthetic",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "train",
                    "label": "fall",
                },
                source_sha256="b" * 64,
                settings=settings,
                frames=selected_frames,
            )

            variants_path = root / "variants.json"
            variants_path.write_text(
                json.dumps({"schema_version": 1, "variants": [{"name": "baseline"}]}),
                encoding="utf-8",
            )
            report_path = root / "report.json"
            failure_analysis_path = root / "failure-analysis.json"
            with contextlib.redirect_stdout(io.StringIO()):
                exit_code = evaluate_cached_rules(
                    [
                        "--mode",
                        "calibrate",
                        "--cache-id",
                        cache_id,
                        "--cache-root",
                        str(root / "cache"),
                        "--manifest",
                        str(manifest_path),
                        "--variants",
                        str(variants_path),
                        "--output",
                        str(report_path),
                        "--failure-analysis-output",
                        str(failure_analysis_path),
                    ]
                )

            self.assertEqual(exit_code, 0)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            failure_analysis = json.loads(
                failure_analysis_path.read_text(encoding="utf-8")
            )
            self.assertEqual(report["split"], "train")
            self.assertEqual(report["events"], 1)
            self.assertEqual(report["variants"]["baseline"]["frames"], len(observed_frames))
            self.assertEqual(report["variants"]["baseline"]["fn"], 1)
            self.assertEqual(
                report["variants"]["baseline"]["by_dataset"]["synthetic"]["fn"],
                1,
            )
            self.assertEqual(
                report["variants"]["baseline"]["by_dataset"]["synthetic"]["frames"],
                len(observed_frames),
            )
            self.assertEqual(failure_analysis["split"], "train")
            self.assertEqual(
                failure_analysis["variants"]["baseline"][0]["event_id"],
                "synthetic-train",
            )
            self.assertFalse(
                failure_analysis["variants"]["baseline"][0]["predicted_fall"]
            )
            self.assertEqual(
                failure_analysis["variants"]["baseline"][0]["fall_status_counts"],
                {"NORMAL": len(observed_frames)},
            )
            self.assertEqual(
                failure_analysis["variants"]["baseline"][0]["raw_posture_counts"],
                {"UNKNOWN": 3, "ABSTAINED": 6},
            )
            self.assertEqual(
                failure_analysis["variants"]["baseline"][0][
                    "tracking_reason_counts"
                ],
                {"sin_deteccion": len(observed_frames) - 3},
            )
            self.assertEqual(
                failure_analysis["variants"]["baseline"][0]["fall_reason_counts"],
                {
                    "pose_no_fiable": 3,
                    "sin_deteccion": len(observed_frames) - 3,
                },
            )
            self.assertEqual(
                failure_analysis["false_positive_events"]["baseline"],
                [],
            )

            cache_path = (
                root
                / "cache"
                / cache_id
                / "train"
                / "synthetic"
                / "group-1"
                / "synthetic-train.jsonl"
            )
            records = [
                json.loads(line)
                for line in cache_path.read_text(encoding="utf-8").splitlines()
            ]
            cached_frames = [record for record in records if record["type"] == "frame"]
            self.assertEqual(
                [
                    (record["frame_index"], record["timestamp_ns"])
                    for record in cached_frames
                ],
                [(index, timestamp) for index, timestamp, _ in observed_frames],
            )
            self.assertTrue(
                all(len(record["detections"]) == 1 for record in cached_frames[:3])
            )
            self.assertTrue(
                all(record["detections"] == [] for record in cached_frames[3:])
            )


if __name__ == "__main__":
    unittest.main()
