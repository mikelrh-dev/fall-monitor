import tempfile
import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import warnings
from zipfile import ZipFile

from fallmonitor.experimentacion.fuentes_video import (
    iter_urfall_frames,
    iter_video_frames,
    read_timestamp_table,
    urfall_source_coverage,
)


class VideoSourceTest(unittest.TestCase):
    def test_urfall_frames_keep_sidecar_timestamps_and_original_indices(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "adl-01-cam0-rgb.zip"
            timestamp_path = root / "adl-01-data.csv"
            with ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "adl-01-cam0-rgb/adl-01-cam0-rgb-001.png", b"frame-one"
                )
                archive.writestr(
                    "adl-01-cam0-rgb/adl-01-cam0-rgb-002.png", b"frame-two"
                )
                archive.writestr(
                    "adl-01-cam0-rgb/adl-01-cam0-rgb-003.png", b"frame-three"
                )
            timestamp_path.write_text("1,0\n2,33\n3,68\n", encoding="utf-8")
            event = {
                "video_path": archive_path,
                "timestamp_path": timestamp_path,
            }

            frames = list(
                iter_urfall_frames(event, decode_image=lambda payload: payload)
            )

            self.assertEqual(
                [(index, timestamp) for index, timestamp, _ in frames],
                [(1, 0), (2, 33_000_000), (3, 68_000_000)],
            )
            self.assertEqual(
                [image for _, _, image in frames],
                [b"frame-one", b"frame-two", b"frame-three"],
            )

    def test_rejects_timestamp_table_with_duplicate_frame_indices(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "times.csv"
            path.write_text("1,0\n1,33\n", encoding="utf-8")

            with self.assertRaises(ValueError):
                read_timestamp_table(path)

    def test_reports_but_does_not_invent_missing_urfall_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "adl-37-cam0-rgb.zip"
            timestamp_path = root / "adl-37-data.csv"
            with ZipFile(archive_path, "w") as archive:
                for index in range(1, 4):
                    archive.writestr(
                        f"adl-37-cam0-rgb/adl-37-cam0-rgb-{index:03d}.png",
                        f"frame-{index}".encode(),
                    )
            timestamp_path.write_text("1,0\n3,68\n", encoding="utf-8")
            event = {
                "video_path": archive_path,
                "timestamp_path": timestamp_path,
                "n_frames_source": "3",
            }

            coverage = urfall_source_coverage(event)
            frames = list(
                iter_urfall_frames(event, decode_image=lambda payload: payload)
            )

            self.assertFalse(coverage["complete"])
            self.assertEqual(coverage["untimed_indices"], [2])
            self.assertEqual([frame[0] for frame in frames], [1, 3])

    def test_video_source_count_mismatch_warns_but_keeps_decoded_source_frames(self):
        class Capture:
            def __init__(self):
                self.frames = iter(
                    [(True, "source-frame-0"), (True, "source-frame-1"), (False, None)]
                )
                self.timestamps = iter([0.0, 33.333])

            def isOpened(self):
                return True

            def read(self):
                return next(self.frames)

            def get(self, _property):
                return next(self.timestamps)

            def release(self):
                pass

        capture = Capture()
        fake_cv2 = SimpleNamespace(
            VideoCapture=lambda *_args: capture,
            CAP_FFMPEG=0,
            CAP_PROP_POS_MSEC=1,
        )
        event = {
            "video_path": "source.mp4",
            "n_frames": "17",
            "n_frames_source": "17",
        }

        with patch.dict(sys.modules, {"cv2": fake_cv2}):
            with self.assertWarnsRegex(RuntimeWarning, "decodificó 2.*declara 17"):
                frames = list(iter_video_frames(event))

        self.assertEqual(
            [(frame_index, timestamp_ns) for frame_index, timestamp_ns, _ in frames],
            [(0, 0), (1, 33_333_000)],
        )


if __name__ == "__main__":
    unittest.main()
