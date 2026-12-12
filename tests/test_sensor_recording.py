import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import yaml

from utils.proc_utils import KeypointsKFProcessor
from utils.sensor_io import SensorConfig, FramePreprocessor, make_detector
from utils.sensor_recording import ExperimentRecorder
from utils.sensor_reference import save_reference, load_reference


ROOT = Path(__file__).resolve().parents[1]
POINTS = np.array([(x, y) for y in (30, 70, 110, 150) for x in (30, 70, 110, 150, 190)], np.float32)


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def image(offset=0, blank=False):
    frame = np.full((180, 220, 3), 255, np.uint8)
    if not blank:
        for x, y in POINTS:
            cv2.circle(frame, (int(x + offset), int(y)), 4, (0, 0, 0), -1)
    return frame


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        payload = {
            "name": "recording-test", "camera_path": "/dev/video0", "raw_w": 220, "raw_h": 180,
            "fps": 30, "num_kpts": 20, "camera": {"undistort": False},
            "tracking": {"reference_path": "reference.npz"},
            "reference": {"sample_frames": 2}, "recording": {"output_dir": "records"},
        }
        path = self.folder / "config.yaml"
        path.write_text(yaml.safe_dump(payload), encoding="utf-8")
        self.config = SensorConfig(path)
        self.preprocess = FramePreprocessor(self.config)
        save_reference(self.config, self.preprocess, POINTS, np.zeros(20), image())
        self.reference, self.metadata = load_reference(self.config, self.preprocess)
        self.tracker = KeypointsKFProcessor(self.reference, make_detector(self.config, self.preprocess), sort_tolerance=None)
        self.check = script("check_recording").check_recording

    def recorder(self):
        recorder = ExperimentRecorder(self.config, self.preprocess, self.reference, self.metadata, self.tracker)
        self.addCleanup(recorder.close)
        return recorder

    def write(self, recorder, frame, index):
        result = self.tracker(self.preprocess(frame))
        recorder.write(index, 10000000000 + index * 40000000, 20000000000 + index * 40000000,
                       frame, result, preprocess_ms=0.1, tracking_ms=0.5)
        return result

    def test_lossless_alignment_empty_candidates_events_and_midrun_replay(self):
        for _ in range(8):
            self.tracker(image(2))
        before = self.tracker.kf_x.copy()
        recorder = self.recorder()
        frames = [image(3), image(blank=True), image(2)]
        for index, frame in enumerate(frames, start=50):
            self.write(recorder, frame, index)
            recorder.mark_event("interference_start" if index == 50 else "interference_end")
        recorder.close()
        for index, frame in enumerate(frames):
            np.testing.assert_array_equal(cv2.imread(str(recorder.path / "raw" / f"{index:08d}.png")), frame)
        with np.load(recorder.path / "initial_tracker.npz") as state:
            np.testing.assert_array_equal(state["kf_x"], before)
        frame_rows = rows(recorder.path / "frames.csv")
        self.assertEqual([r["frame"] for r in frame_rows], ["50", "51", "52"])
        self.assertEqual(frame_rows[1]["candidate_count"], "0")
        self.assertEqual(frame_rows[1]["valid_count"], "0")
        invalid = rows(recorder.path / "displacements.csv")[20:40]
        self.assertTrue(all(r["dx_px"] == "" for r in invalid))
        report = self.check(recorder.path, replay=True)
        self.assertTrue(report["replay_matches"])
        self.assertAlmostEqual(report["program_valid_rate"], 2 / 3)
        self.assertAlmostEqual(report["host_read_fps"], 25)

    def test_failed_png_write_cannot_be_marked_complete(self):
        recorder = self.recorder()
        self.write(recorder, image(), 0)
        with mock.patch("utils.sensor_recording.cv2.imencode", return_value=(False, None)):
            with self.assertRaises(OSError):
                self.write(recorder, image(), 1)
        recorder.close()
        metadata = json.loads((recorder.path / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], "interrupted")
        self.assertEqual(metadata["committed_frames"], 1)
        self.assertEqual(len(rows(recorder.path / "frames.csv")), 1)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.check(recorder.path)

    def test_clock_resolution_can_give_equal_read_timestamps(self):
        recorder = self.recorder()
        for index in range(2):
            frame = image(index)
            recorder.write(index, 100, 200, frame, self.tracker(frame), preprocess_ms=0, tracking_ms=1)
        recorder.close()
        self.assertIsNone(self.check(recorder.path, replay=True)["host_read_fps"])

    def test_disk_error_does_not_commit_frame(self):
        recorder = self.recorder()
        with mock.patch("utils.sensor_recording.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.write(recorder, image(), 0)
        recorder.close()
        self.assertEqual(len(rows(recorder.path / "frames.csv")), 0)
        self.assertEqual(json.loads((recorder.path / "metadata.json").read_text())["status"], "interrupted")

    def test_checker_detects_corrupted_png_and_missing_rows(self):
        recorder = self.recorder()
        self.write(recorder, image(), 0)
        recorder.close()
        png = recorder.path / "raw/00000000.png"
        original = png.read_bytes()
        png.write_bytes(original + b"corrupted")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.check(recorder.path)
        png.write_bytes(original)
        csv_path = recorder.path / "displacements.csv"
        lines = csv_path.read_text().splitlines()
        csv_path.write_text("\n".join(lines[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "row count"):
            self.check(recorder.path)

    def test_restart_creates_new_directory_and_keeps_state(self):
        first = self.recorder()
        self.write(first, image(2), 10)
        first.close()
        state = self.tracker.kf_x.copy()
        second = self.recorder()
        self.write(second, image(3), 11)
        second.close()
        self.assertNotEqual(first.path, second.path)
        with np.load(second.path / "initial_tracker.npz") as initial:
            np.testing.assert_array_equal(initial["kf_x"], state)
        self.assertTrue(self.check(second.path, replay=True)["replay_matches"])

    def test_live_record_toggle_and_events(self):
        live = script("sensor_live")
        camera = mock.MagicMock()
        camera.__enter__.return_value = camera
        camera.read.side_effect = [image(1), image(2), image(blank=True), image(2), image(3), image(3)]
        with (
            mock.patch.object(live, "SensorCamera", return_value=camera),
            mock.patch.object(live, "ensure_gui"),
            mock.patch.object(live.cv2, "imshow"),
            mock.patch.object(live.cv2, "destroyAllWindows"),
            mock.patch.object(live.cv2, "getWindowProperty", return_value=1),
            mock.patch.object(live.cv2, "waitKey", side_effect=[ord(k) for k in "r12rrq"]),
            mock.patch.object(sys, "argv", ["sensor_live.py", "--config", str(self.config.path)]),
        ):
            live.main()
        recordings = sorted(self.config.output_dir.iterdir())
        self.assertEqual(len(recordings), 2)
        self.assertEqual([r["frame"] for r in rows(recordings[0] / "frames.csv")], ["1", "2", "3"])
        self.assertEqual(len(rows(recordings[0] / "events.csv")), 2)
        for recording in recordings:
            checked = self.check(recording, replay=True)
            self.assertTrue(checked["replay_matches"])
            self.assertEqual(checked["detector"], {"name": "baseline"})

    def test_live_detector_selection_recording_and_comparison(self):
        live = script("sensor_live")
        compare = script("compare_adaptive_recording").compare_recording
        shaded = (image(2) * np.linspace(.45, 1, 220)[None, :, None]).astype(np.uint8)
        for name in ("baseline", "adaptive"):
            with self.subTest(detector=name):
                camera = mock.MagicMock()
                camera.__enter__.return_value = camera
                camera.read.side_effect = [image(1), shaded, shaded, image(1)]
                args = ["sensor_live.py", "--config", str(self.config.path), "--detector", name]
                with (
                    mock.patch.object(live, "SensorCamera", return_value=camera),
                    mock.patch.object(live, "ensure_gui"),
                    mock.patch.object(live.cv2, "imshow") as show,
                    mock.patch.object(live.cv2, "destroyAllWindows"),
                    mock.patch.object(live.cv2, "getWindowProperty", return_value=1),
                    mock.patch.object(live.cv2, "waitKey", side_effect=list(map(ord, "r12q"))),
                    mock.patch.object(sys, "argv", args),
                ):
                    live.main()
                self.assertIn(name, show.call_args.args[0])
                recording = max(self.config.output_dir.iterdir())
                checked = self.check(recording, replay=True)
                self.assertEqual(checked["detector"]["name"], name)
                self.assertEqual(checked["events"], 2)
                self.assertTrue(checked["replay_matches"])
                count = int(rows(recording / "frames.csv")[0]["valid_count"])
                if name == "adaptive":
                    self.assertEqual(count, 20)
                    self.assertEqual(checked["detector"], {"name": "adaptive", "block_size": 31, "c": 5})
                    self.assertTrue((recording / "source/utils/sensor_adaptive_detection.py").is_file())
                    with self.assertRaisesRegex(ValueError, "录制参数"):
                        compare(recording, self.folder / "wrong_parameters", c=7)
                else:
                    self.assertLess(count, 20)
                report = compare(recording, self.folder / name, repeats=1)
                self.assertTrue(report[f"{name}_replay_matches_recording"])
                self.assertTrue(report[f"{name}_replay_audit"]["valid_flags_match_recording"])
                self.assertGreater(report["methods"]["adaptive"]["program_valid_rate"],
                                   report["methods"]["baseline"]["program_valid_rate"])

    def test_legacy_recording_defaults_to_baseline_and_unknown_detector_fails(self):
        recorder = self.recorder()
        self.write(recorder, image(), 0)
        recorder.close()
        path = recorder.path / "metadata.json"
        metadata = json.loads(path.read_text(encoding="utf-8"))
        del metadata["detector"]
        path.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(self.check(recorder.path, replay=True)["detector"], {"name": "baseline"})
        metadata["detector"] = {"name": "unknown"}
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "未知检测器"):
            self.check(recorder.path, replay=True)

    def test_headless_record_and_capture_failure(self):
        live = script("sensor_live")
        camera = mock.MagicMock()
        camera.__enter__.return_value = camera
        camera.read.side_effect = [image(), image(1)]
        args = ["sensor_live.py", "--config", str(self.config.path), "--record", "--headless", "--max-frames", "2"]
        with mock.patch.object(live, "SensorCamera", return_value=camera), mock.patch.object(sys, "argv", args):
            live.main()
        first = next(self.config.output_dir.iterdir())
        self.assertTrue(self.check(first, replay=True)["replay_matches"])
        camera.read.side_effect = [image(), OSError("camera disconnected")]
        with mock.patch.object(live, "SensorCamera", return_value=camera), mock.patch.object(sys, "argv", args):
            with self.assertRaises(OSError):
                live.main()
        second = next(p for p in self.config.output_dir.iterdir() if p != first)
        self.assertEqual(json.loads((second / "metadata.json").read_text(encoding="utf-8"))["status"], "interrupted")


if __name__ == "__main__":
    unittest.main()
