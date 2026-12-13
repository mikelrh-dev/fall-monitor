import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import preparar_dataset_temporal as prepare_dataset
from fallmonitor.experimentacion.dataset_temporal import TemporalDatasetSettings


class TemporalDatasetCliTest(unittest.TestCase):
    def test_extract_cli_parses_event_specific_exclusion_reasons(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            events = [
                {
                    "event_id": "excluded-event",
                    "dataset": "sample",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "val",
                    "label": "fall",
                }
            ]
            with (
                patch.object(prepare_dataset, "load_video_events", return_value=events),
                patch.object(prepare_dataset, "_extract", return_value=0) as extract,
            ):
                status = prepare_dataset.main(
                    [
                        "--mode",
                        "extract",
                        "--manifest",
                        str(root / "manifest.csv"),
                        "--video-root",
                        str(root / "videos"),
                        "--event-allowlist",
                        str(root / "allowlist.csv"),
                        "--output-root",
                        str(root / "output"),
                        "--exclude-event-id",
                        "excluded-event",
                        "--exclude-event-reason",
                        "excluded-event=source duration could not be verified",
                    ]
                )

            self.assertEqual(status, 0)
            self.assertEqual(extract.call_args.kwargs["exclusion_reasons"], {
                "excluded-event": "source duration could not be verified"
            })

    def test_extract_records_event_specific_exclusion_reasons(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            events = [
                {
                    "event_id": "included-event",
                    "dataset": "sample",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "train",
                    "label": "fall",
                    "source_type": "video",
                    "video_path": root / "source.mp4",
                },
                {
                    "event_id": "excluded-a",
                    "dataset": "sample",
                    "subject": "person-2",
                    "group": "group-2",
                    "split": "val",
                    "label": "not_fallen",
                    "source_type": "video",
                    "video_path": root / "excluded-a.mp4",
                },
                {
                    "event_id": "excluded-b",
                    "dataset": "sample",
                    "subject": "person-3",
                    "group": "group-3",
                    "split": "val",
                    "label": "not_fallen",
                    "source_type": "video",
                    "video_path": root / "excluded-b.mp4",
                },
            ]
            output = io.StringIO()
            reasons = {"excluded-a": "reason A", "excluded-b": "reason B"}

            with (
                patch.object(
                    prepare_dataset,
                    "_limit_extraction_cpu",
                    return_value={"priority": "test", "gpu_used": False},
                ),
                patch.object(
                    prepare_dataset,
                    "iter_event_frames",
                    return_value=iter([(0, 0, "frame")]),
                ),
                patch.object(
                    prepare_dataset,
                    "source_files_sha256",
                    return_value="a" * 64,
                ),
                patch.object(
                    prepare_dataset,
                    "_encode_jpeg",
                    return_value=b"jpeg",
                ),
                contextlib.redirect_stdout(output),
            ):
                status = prepare_dataset._extract(
                    events=events,
                    settings=TemporalDatasetSettings(),
                    output_root=root / "temporal",
                    dataset_kind="full",
                    exclusion_ids=list(reasons),
                    exclusion_reasons=reasons,
                )

            report = json.loads(output.getvalue())
            manifest = json.loads(
                Path(report["dataset_manifest"]).read_text(encoding="utf-8")
            )
            self.assertEqual(status, 0)
            self.assertEqual(
                manifest["exclusions"],
                [
                    {"event_id": "excluded-a", "reason": "reason A"},
                    {"event_id": "excluded-b", "reason": "reason B"},
                ],
            )

    def test_extract_records_explicit_event_exclusion_without_touching_source_manifest(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_manifest = root / "splits.csv"
            original_bytes = b"original manifest bytes\n"
            source_manifest.write_bytes(original_bytes)
            events = [
                {
                    "event_id": "included-event",
                    "dataset": "sample",
                    "subject": "person-1",
                    "group": "group-1",
                    "split": "train",
                    "label": "fall",
                    "source_type": "video",
                    "video_path": root / "source.mp4",
                },
                {
                    "event_id": "urfall__adl-37",
                    "dataset": "urfall",
                    "subject": "adl",
                    "group": "adl",
                    "split": "val",
                    "label": "not_fallen",
                    "source_type": "urfall_zip_sequence",
                    "video_path": None,
                },
            ]
            output = io.StringIO()

            with (
                patch.object(
                    prepare_dataset,
                    "_limit_extraction_cpu",
                    return_value={"priority": "test", "gpu_used": False},
                ),
                patch.object(
                    prepare_dataset,
                    "iter_event_frames",
                    return_value=iter([(0, 0, "frame")]),
                ),
                patch.object(
                    prepare_dataset,
                    "source_files_sha256",
                    return_value="a" * 64,
                ),
                patch.object(
                    prepare_dataset,
                    "_encode_jpeg",
                    return_value=b"jpeg",
                ),
                contextlib.redirect_stdout(output),
            ):
                status = prepare_dataset._extract(
                    events=events,
                    settings=TemporalDatasetSettings(),
                    output_root=root / "temporal",
                    dataset_kind="full",
                    exclusion_ids=["urfall__adl-37"],
                    exclusion_reason=(
                        "The original per-frame timestamps could not be recovered."
                    ),
                )

            report = json.loads(output.getvalue())
            dataset_manifest = Path(report["dataset_manifest"])
            document = json.loads(dataset_manifest.read_text(encoding="utf-8"))
            self.assertEqual(status, 0)
            self.assertEqual(report["events"], 1)
            self.assertEqual(
                [event["event_id"] for event in document["included_events"]],
                ["included-event"],
            )
            self.assertEqual(
                document["exclusions"],
                [
                    {
                        "event_id": "urfall__adl-37",
                        "reason": "The original per-frame timestamps could not be recovered.",
                    }
                ],
            )
            self.assertEqual(source_manifest.read_bytes(), original_bytes)

    def test_rejects_excluding_an_event_outside_the_authorized_allowlist(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(
                prepare_dataset,
                "_limit_extraction_cpu",
                return_value={"priority": "test", "gpu_used": False},
            ):
                with self.assertRaisesRegex(ValueError, "no presente en train/val"):
                    prepare_dataset._extract(
                        events=[],
                        settings=TemporalDatasetSettings(),
                        output_root=Path(temporary_directory),
                        exclusion_ids=["test-event"],
                        exclusion_reason="not allowed",
                    )


if __name__ == "__main__":
    unittest.main()
