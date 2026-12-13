import json
import tempfile
import unittest
from pathlib import Path

from fallmonitor.experimentacion.dataset_temporal import (
    TemporalDatasetSettings,
    write_temporal_dataset_manifest,
    write_event_dataset,
)


class TemporalDatasetTest(unittest.TestCase):
    def test_extracts_only_existing_sampled_frames_with_source_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            event = {
                "event_id": "event-1",
                "dataset": "sample",
                "subject": "person-1",
                "group": "group-1",
                "split": "train",
                "label": "fall",
            }
            frames = [
                (0, 0, "source-frame-0"),
                (1, 33_333_333, "source-frame-1"),
                (2, 66_666_667, "source-frame-2"),
                (3, 125_000_000, "source-frame-3"),
            ]
            encoded = []

            def encode_jpeg(frame, quality):
                encoded.append((frame, quality))
                return frame.encode("utf-8")

            result = write_event_dataset(
                output_root=root,
                dataset_id="dataset-id",
                event=event,
                frames=frames,
                source_sha256="a" * 64,
                settings=TemporalDatasetSettings(sample_fps=8.0, jpeg_quality=95),
                encode_jpeg=encode_jpeg,
            )

            self.assertEqual(result["frame_count"], 2)
            self.assertEqual(encoded, [("source-frame-0", 95), ("source-frame-3", 95)])
            event_directory = root / "dataset-id" / "train" / "sample" / "group-1" / "event-1"
            manifest_lines = (event_directory / "manifest.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            header, first, second, footer = map(json.loads, manifest_lines)
            self.assertEqual(header["type"], "header")
            self.assertEqual(first["source_frame_index"], 0)
            self.assertEqual(first["timestamp_ns"], 0)
            self.assertEqual(first["subject"], "person-1")
            self.assertEqual(first["split"], "train")
            self.assertEqual(second["source_frame_index"], 3)
            self.assertEqual(second["timestamp_ns"], 125_000_000)
            self.assertEqual(footer["type"], "complete")
            self.assertTrue((event_directory / first["image"]).is_file())
            self.assertTrue((event_directory / second["image"]).is_file())

    def test_complete_event_is_verified_and_reused_without_overwriting_images(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            args = {
                "output_root": root,
                "dataset_id": "dataset-id",
                "event": {
                    "event_id": "event-2",
                    "dataset": "sample",
                    "subject": "person-2",
                    "group": "group-2",
                    "split": "val",
                    "label": "not_fallen",
                },
                "frames": [(0, 0, "frame")],
                "source_sha256": "b" * 64,
                "settings": TemporalDatasetSettings(),
                "encode_jpeg": lambda frame, quality: b"jpeg",
            }
            first = write_event_dataset(**args)
            second = write_event_dataset(
                **{**args, "encode_jpeg": lambda frame, quality: self.fail("unexpected re-encode")}
            )

            self.assertEqual(first["frame_count"], second["frame_count"])
            self.assertEqual(first["image_bytes"], second["image_bytes"])
            self.assertTrue(second["reused"])

    def test_resume_reconciles_image_written_before_interrupted_ledger_append(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            event = {
                "event_id": "event-3",
                "dataset": "sample",
                "subject": "person-3",
                "group": "group-3",
                "split": "train",
                "label": "fall",
            }
            settings = TemporalDatasetSettings()
            event_directory = root / "dataset-id" / "train" / "sample" / "group-3" / "event-3"
            event_directory.mkdir(parents=True)
            (event_directory / "manifest.jsonl.partial").write_text(
                json.dumps(
                    {
                        "type": "header",
                        "schema_version": 1,
                        "dataset_id": "dataset-id",
                        "settings": {
                            "sample_fps": 8.0,
                            "jpeg_quality": 95,
                            "max_frames_per_event": None,
                        },
                        "source_sha256": "c" * 64,
                        "event_id": "event-3",
                        "dataset": "sample",
                        "subject": "person-3",
                        "group": "group-3",
                        "split": "train",
                        "label": "fall",
                        "source_coverage": None,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n",
                encoding="utf-8",
            )
            (event_directory / "frame_00000000_t0000000000000000.jpg").write_bytes(
                b"jpeg"
            )

            result = write_event_dataset(
                output_root=root,
                dataset_id="dataset-id",
                event=event,
                frames=[(0, 0, "frame")],
                source_sha256="c" * 64,
                settings=settings,
                encode_jpeg=lambda frame, quality: b"jpeg",
            )

            self.assertEqual(result["frame_count"], 1)
            self.assertTrue((event_directory / "manifest.jsonl").is_file())
            self.assertFalse((event_directory / "manifest.jsonl.partial").exists())

    def test_rejects_non_train_val_event_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            event = {
                "event_id": "reserved",
                "dataset": "sample",
                "subject": "person-1",
                "group": "group-1",
                "split": "test",
                "label": "fall",
            }

            with self.assertRaises(ValueError):
                write_event_dataset(
                    output_root=Path(temporary_directory),
                    dataset_id="dataset-id",
                    event=event,
                    frames=[],
                    source_sha256="a" * 64,
                    settings=TemporalDatasetSettings(),
                    encode_jpeg=lambda frame, quality: b"jpeg",
                )

    def test_pilot_settings_limit_frames_without_changing_sampling_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            settings = TemporalDatasetSettings(max_frames_per_event=2)
            event = {
                "event_id": "pilot-event",
                "dataset": "sample",
                "subject": "person-1",
                "group": "group-1",
                "split": "val",
            }

            result = write_event_dataset(
                output_root=root,
                dataset_id="pilot-id",
                event=event,
                frames=[
                    (0, 0, "frame-0"),
                    (1, 125_000_000, "frame-1"),
                    (2, 250_000_000, "frame-2"),
                    (3, 375_000_000, "frame-3"),
                ],
                source_sha256="e" * 64,
                settings=settings,
                encode_jpeg=lambda frame, quality: frame.encode(),
            )
            directory = root / "pilot-id" / "val" / "sample" / "group-1" / "pilot-event"
            records = [
                json.loads(line)
                for line in (directory / "manifest.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

            self.assertEqual(result["frame_count"], 2)
            self.assertEqual(
                [record["source_frame_index"] for record in records if record["type"] == "frame"],
                [0, 1],
            )
            self.assertEqual(records[0]["settings"]["max_frames_per_event"], 2)

    def test_dataset_manifest_records_explicit_exclusions_and_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            settings = TemporalDatasetSettings()
            events = [
                {
                    "event_id": "included",
                    "dataset": "sample",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "train",
                    "label": "fall",
                }
            ]
            exclusions = [
                {
                    "event_id": "urfall__adl-37",
                    "reason": "Original per-frame timestamps are unavailable.",
                }
            ]

            path = write_temporal_dataset_manifest(
                output_root=root,
                dataset_id="dataset-id",
                settings=settings,
                events=events,
                exclusions=exclusions,
                dataset_kind="full",
            )
            document = json.loads(path.read_text(encoding="utf-8"))
            reused = write_temporal_dataset_manifest(
                output_root=root,
                dataset_id="dataset-id",
                settings=settings,
                events=events,
                exclusions=exclusions,
                dataset_kind="full",
            )

            self.assertEqual(path, reused)
            self.assertEqual(
                [entry["event_id"] for entry in document["included_events"]],
                ["included"],
            )
            self.assertEqual(document["exclusions"], exclusions)
            with self.assertRaises(ValueError):
                write_temporal_dataset_manifest(
                    output_root=root,
                    dataset_id="dataset-id",
                    settings=settings,
                    events=events,
                    exclusions=[],
                    dataset_kind="full",
                )


if __name__ == "__main__":
    unittest.main()
