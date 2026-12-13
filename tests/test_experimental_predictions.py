import unittest
import csv
import tempfile
from pathlib import Path
from zipfile import ZipFile

from fallmonitor.experimentacion.predicciones import (
    CACHE_SCHEMA_VERSION,
    InferenceSettings,
    cache_identity,
    load_video_events,
    serialize_frame_prediction,
    sampled_frames,
)
from fallmonitor.contracts import Detection, Keypoint


class PredictionCacheTest(unittest.TestCase):
    def test_cache_identity_changes_when_inference_settings_change(self):
        baseline = InferenceSettings(weights_sha256="a" * 64, imgsz=1280)
        changed = InferenceSettings(
            weights_sha256="a" * 64, imgsz=960
        )

        self.assertNotEqual(
            cache_identity(baseline, manifest_sha256="b" * 64),
            cache_identity(changed, manifest_sha256="b" * 64),
        )

    def test_cache_identity_changes_when_batch_size_changes(self):
        baseline = InferenceSettings(weights_sha256="a" * 64, batch_size=1)
        changed = InferenceSettings(weights_sha256="a" * 64, batch_size=4)

        self.assertNotEqual(
            cache_identity(baseline, manifest_sha256="b" * 64),
            cache_identity(changed, manifest_sha256="b" * 64),
        )

    def test_empty_detection_frame_is_persisted_with_event_metadata_and_timestamp(self):
        record = serialize_frame_prediction(
            event={
                "event_id": "event-1",
                "subject": "subject-1",
                "group": "group-1",
                "split": "train",
            },
            frame_index=24,
            timestamp_ns=3_000_000_000,
            detections=(),
        )

        self.assertEqual(record["schema_version"], CACHE_SCHEMA_VERSION)
        self.assertEqual(record["event_id"], "event-1")
        self.assertEqual(record["subject"], "subject-1")
        self.assertEqual(record["group"], "group-1")
        self.assertEqual(record["split"], "train")
        self.assertEqual(record["frame_index"], 24)
        self.assertEqual(record["timestamp_ns"], 3_000_000_000)
        self.assertEqual(record["detections"], [])

    def test_serializes_every_detection_box_confidence_and_coco_keypoint(self):
        detection = Detection(
            bbox=(1.0, 2.0, 30.0, 40.0),
            confidence=0.87,
            keypoints=tuple(Keypoint(float(i), float(i + 1), 0.7) for i in range(17)),
        )
        record = serialize_frame_prediction(
            event={
                "event_id": "event-2",
                "subject": "subject-2",
                "group": "group-2",
                "split": "val",
            },
            frame_index=5,
            timestamp_ns=625_000_000,
            detections=(detection,),
        )

        serialized = record["detections"][0]
        self.assertEqual(serialized["bbox_xyxy"], [1.0, 2.0, 30.0, 40.0])
        self.assertEqual(serialized["confidence"], 0.87)
        self.assertEqual(len(serialized["keypoints"]), 17)
        self.assertEqual(serialized["keypoints"][16], [16.0, 17.0, 0.7])

    def test_manifest_resolution_returns_only_train_and_val_event_video_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_root = root / "videos"
            event_dir = video_root / "dataset" / "subject-1" / "event-1"
            event_dir.mkdir(parents=True)
            video_path = event_dir.with_suffix(".mp4")
            video_path.touch()
            manifest_path = root / "splits.csv"
            fields = [
                "event_id", "dataset", "split", "label_norm", "group",
                "video", "frames_path",
            ]
            with manifest_path.open("w", newline="", encoding="utf-8") as manifest:
                writer = csv.DictWriter(manifest, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "event-1",
                        "dataset": "dataset",
                        "split": "train",
                        "label_norm": "fall",
                        "group": "subject-1",
                        "video": "event-1",
                        "frames_path": "frozen/dataset/subject-1/event-1",
                    }
                )
                writer.writerow(
                    {
                        "event_id": "reserved",
                        "dataset": "dataset",
                        "split": "test",
                        "label_norm": "fall",
                        "group": "subject-1",
                        "video": "reserved",
                        "frames_path": "frozen/dataset/subject-1/reserved",
                    }
                )

            events = load_video_events(manifest_path, video_root, split="train")

            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["event_id"], "event-1")
            self.assertEqual(events[0]["subject"], "subject-1")
            self.assertEqual(events[0]["split"], "train")
            self.assertEqual(events[0]["video_path"], video_path.resolve())

    def test_manifest_resolution_supports_urfall_archive_and_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            urfall = root / "videos" / "urfall"
            archive_path = urfall / "adl" / "adl-01-cam0-rgb.zip"
            archive_path.parent.mkdir(parents=True)
            with ZipFile(archive_path, "w") as archive:
                archive.writestr("adl-01-cam0-rgb/adl-01-cam0-rgb-001.png", b"")
            timestamps_path = urfall / "metadatos" / "tiempos" / "adl-01-data.csv"
            timestamps_path.parent.mkdir(parents=True)
            timestamps_path.write_text("1,0\n", encoding="utf-8")
            manifest_path = root / "splits.csv"
            with manifest_path.open("w", newline="", encoding="utf-8") as manifest:
                writer = csv.DictWriter(
                    manifest,
                    fieldnames=[
                        "event_id", "dataset", "split", "label_norm", "group",
                        "video", "frames_path",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "event_id": "urfall__adl-01",
                        "dataset": "urfall",
                        "split": "val",
                        "label_norm": "not_fallen",
                        "group": "adl",
                        "video": "adl-01",
                        "frames_path": "frozen/urfall/adl/adl-01",
                    }
                )

            events = load_video_events(manifest_path, root / "videos", split="val")

            self.assertEqual(events[0]["source_type"], "urfall_zip_sequence")
            self.assertEqual(events[0]["video_path"], archive_path.resolve())
            self.assertEqual(events[0]["timestamp_path"], timestamps_path.resolve())

    def test_video_manifest_is_filtered_by_authorized_event_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_directory = root / "videos" / "sample" / "subject-1"
            source_directory.mkdir(parents=True)
            allowed_video = source_directory / "allowed.mp4"
            reserved_video = source_directory / "reserved.mp4"
            allowed_video.touch()
            reserved_video.touch()
            source_manifest = root / "splits.csv"
            with source_manifest.open("w", newline="", encoding="utf-8") as manifest:
                writer = csv.DictWriter(
                    manifest,
                    fieldnames=[
                        "event_id", "dataset", "split", "label_norm", "group",
                        "video", "frames_path",
                    ],
                )
                writer.writeheader()
                for event_id, split, video in (
                    ("allowed", "train", "allowed"),
                    ("reserved", "val", "reserved"),
                ):
                    writer.writerow(
                        {
                            "event_id": event_id,
                            "dataset": "sample",
                            "split": split,
                            "label_norm": "fall",
                            "group": "subject-1",
                            "video": video,
                            "frames_path": f"frozen/sample/subject-1/{video}",
                        }
                    )
            allowlist = root / "keypoints.csv"
            with allowlist.open("w", newline="", encoding="utf-8") as manifest:
                writer = csv.DictWriter(
                    manifest, fieldnames=["event_id", "split"]
                )
                writer.writeheader()
                writer.writerow({"event_id": "allowed", "split": "train"})
                writer.writerow({"event_id": "reserved", "split": "test"})

            events = load_video_events(
                source_manifest,
                root / "videos",
                event_allowlist_path=allowlist,
            )

            self.assertEqual([event["event_id"] for event in events], ["allowed"])

    def test_frame_sampling_uses_observed_timestamps_and_never_interpolates(self):
        frames = [
            (0, 0, "frame-0"),
            (1, 33_333_333, "frame-1"),
            (2, 66_666_667, "frame-2"),
            (3, 125_000_000, "frame-3"),
            (4, 166_666_667, "frame-4"),
            (5, 250_000_000, "frame-5"),
        ]
        selected = list(sampled_frames(frames, sample_fps=8.0))

        self.assertEqual([frame_index for frame_index, _, _ in selected], [0, 3, 5])
        self.assertEqual(
            [timestamp for _, timestamp, _ in selected],
            [0, 125_000_000, 250_000_000],
        )
        self.assertEqual([frame for _, _, frame in selected], ["frame-0", "frame-3", "frame-5"])

    def test_frame_sampling_rejects_non_monotonic_source_timestamps(self):
        with self.assertRaises(ValueError):
            list(
                sampled_frames(
                    [(0, 0, None), (1, 100, None), (2, 99, None)],
                    sample_fps=8.0,
                )
            )


if __name__ == "__main__":
    unittest.main()
