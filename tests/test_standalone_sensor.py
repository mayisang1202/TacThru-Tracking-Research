import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import yaml

from utils.proc_utils import KeypointsKFProcessor, get_default_tacthru_tracker, keypoints_to_array, match_keypoints
from utils.sensor_io import FramePreprocessor, SensorCamera, SensorConfig, make_detector
from utils.sensor_reference import ReferenceCollector, load_reference, save_reference
from utils.sensor_ui import DisplacementRecorder, display_points


ROOT = Path(__file__).resolve().parents[1]
POINTS = np.array([(x, y) for y in (50, 110, 170) for x in (50, 110, 170, 230)], dtype=np.float32)


def marker_frame(offset=0):
    frame = np.full((240, 320, 3), 255, dtype=np.uint8)
    for x, y in POINTS:
        cv2.circle(frame, (int(x + offset), int(y)), 5, (0, 0, 0), -1)
    return frame


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StandaloneTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.config_path = self.directory / "sensor.yaml"
        self.payload = {
            "name": "test",
            "camera_path": str(self.directory / "sample.avi"),
            "raw_w": 320,
            "raw_h": 240,
            "fps": 20,
            "num_kpts": 12,
            "camera": {"undistort": False},
            "tracking": {"reference_path": "reference.npz", "sort_tolerance": 10},
            "reference": {"sample_frames": 3, "max_attempts": 8, "max_jitter": 0.5},
            "recording": {"output_dir": "records"},
        }
        self.reload()

    def reload(self):
        self.config_path.write_text(yaml.safe_dump(self.payload), encoding="utf-8")
        self.config = SensorConfig(self.config_path)
        self.preprocess = FramePreprocessor(self.config)

    def save(self):
        return save_reference(self.config, self.preprocess, POINTS, np.zeros(12), marker_frame())

    def video(self, frames):
        path = Path(self.payload["camera_path"])
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (320, 240))
        self.assertTrue(writer.isOpened())
        for frame in frames:
            writer.write(frame)
        writer.release()
        return path

    def test_actual_blob_detection_arbitrary_count_and_displacement(self):
        detector = make_detector(self.config, self.preprocess)
        self.assertEqual(len(detector(marker_frame())["blobs"]), 12)
        tracker = KeypointsKFProcessor(POINTS, detector, sort_tolerance=None)
        for _ in range(30):
            result = tracker(marker_frame(2))
        self.assertTrue(result["valid"].all())
        np.testing.assert_allclose(result["displacement"], np.tile([2, 0], (12, 1)), atol=0.03)
        self.assertEqual(result["marker"].shape, (12, 2))

    def test_blank_frames_hold_positions_and_can_recover(self):
        tracker = KeypointsKFProcessor(POINTS, sort_tolerance=None, max_distance=6)
        tracker(marker_frame(1))
        previous = tracker.kf_x.copy()
        covariance = tracker.kf_cov.copy()
        for color in (0, 255):
            result = tracker(np.full((240, 320, 3), color, dtype=np.uint8))
            self.assertEqual(result["all_kpts"].shape, (0, 2))
            self.assertFalse(result["valid"].any())
            np.testing.assert_array_equal(result["marker"], previous)
        self.assertTrue(np.all(tracker.kf_cov[:, 0, 0] > covariance[:, 0, 0]))
        self.assertTrue(tracker(marker_frame(1))["valid"].all())
        tracker.reset()
        self.assertEqual(tracker.x_max_dist, 6)

    def test_one_detection_cannot_update_two_markers(self):
        indices, valid = match_keypoints([[0, 0], [2, 0]], [[1, 0]], 5)
        self.assertEqual(valid.sum(), 1)
        self.assertEqual(len(set(indices[valid])), 1)
        indices, valid = match_keypoints([[0, 0], [2, 0]], [[0.9, 0], [5, 0]], 6)
        self.assertTrue(valid.all())
        self.assertEqual(len(set(indices)), 2)
        _, valid = match_keypoints([[0, 0]], [[10, 0]], 10)
        self.assertFalse(valid.any())

    def test_reference_input_validation_and_copy(self):
        for points in ([], [[1, 1], [1, 1]], [[np.nan, 0]], [1, 2, 3]):
            with self.assertRaises(ValueError):
                KeypointsKFProcessor(points)
        source = POINTS.astype(int)
        tracker = KeypointsKFProcessor(source)
        source[:] = 0
        np.testing.assert_array_equal(tracker.kpts_ref, POINTS)

    def test_matching_preserves_subpixel_distances_with_integer_gate(self):
        indices, valid = match_keypoints([[0, 0], [0.5, 0]], [[0.4, 0], [0.1, 0]], 5)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(indices, [1, 0])

    def test_reference_matches_shuffled_frames_before_averaging(self):
        collector = ReferenceCollector(self.config)
        self.assertFalse(collector.add(POINTS[:-1]))
        self.assertTrue(collector.add(POINTS))
        self.assertTrue(collector.add((POINTS + 0.2)[::-1]))
        self.assertTrue(collector.add((POINTS - 0.2)[np.random.default_rng(4).permutation(12)]))
        points, jitter = collector.finish()
        np.testing.assert_allclose(points, POINTS)
        self.assertTrue(np.all(jitter < 0.3))

    def test_reference_rejects_motion_and_exhaustion(self):
        collector = ReferenceCollector(self.config)
        for offset in (0, 0, 2):
            collector.add(POINTS + offset)
        with self.assertRaisesRegex(ValueError, "采集不稳定"):
            collector.finish()
        collector = ReferenceCollector(self.config)
        for _ in range(8):
            collector.add(POINTS[:1])
        self.assertTrue(collector.exhausted)
        self.assertFalse(collector.add(POINTS))
        with self.assertRaises(ValueError):
            collector.finish()

    def test_reference_sample_count_requires_positive_integer(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count):
                self.payload["reference"]["sample_frames"] = count
                with self.assertRaises(ValueError):
                    self.reload()
        self.payload["reference"]["sample_frames"] = 1
        self.reload()
        self.assertEqual(self.config.data["reference"]["sample_frames"], 1)

    def test_single_frame_capture_saves_twenty_points(self):
        self.payload["num_kpts"] = 20
        self.payload["reference"]["sample_frames"] = 1
        self.reload()
        expected = np.array(
            [(x, y) for y in (30, 70, 110, 150, 190) for x in (50, 110, 170, 230)],
            dtype=np.float32,
        )
        frame = np.full((240, 320, 3), 255, dtype=np.uint8)
        for x, y in expected:
            cv2.circle(frame, (int(x), int(y)), 5, (0, 0, 0), -1)
        capture = load_script("capture_reference")
        camera = mock.MagicMock()
        camera.__enter__.return_value = camera
        # Preview, reject a twelve-point frame, then save one valid twenty-point frame.
        camera.read.side_effect = [frame, marker_frame(), frame]
        with (
            mock.patch.object(capture, "SensorCamera", return_value=camera),
            mock.patch.object(capture, "ensure_gui"),
            mock.patch.object(capture.cv2, "imshow"),
            mock.patch.object(capture.cv2, "destroyAllWindows"),
            mock.patch.object(capture.cv2, "getWindowProperty", return_value=1),
            mock.patch.object(capture.cv2, "waitKey", side_effect=[32, -1, ord("s")]),
            mock.patch.object(sys, "argv", ["capture_reference.py", "--config", str(self.config_path)]),
        ):
            capture.main()
        self.assertEqual(camera.read.call_count, 3)
        points, metadata = load_reference(self.config, self.preprocess)
        np.testing.assert_allclose(points, expected, atol=0.1)
        self.assertEqual(metadata["sample_frames"], 1)
        self.assertFalse(metadata["jitter_measured"])
        with np.load(self.config.reference_path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["jitter_px"], np.zeros(20))
        self.assertTrue(self.config.reference_path.with_suffix(".png").exists())

    def test_reference_roundtrip_preserves_ids_and_checks_geometry(self):
        path = self.save()
        points, metadata = load_reference(self.config, self.preprocess)
        np.testing.assert_array_equal(points, POINTS)
        self.assertEqual(metadata["units"], "pixels")
        self.assertTrue(path.with_suffix(".png").exists())
        with self.assertRaises(FileExistsError):
            self.save()
        # Display-only changes must not invalidate the tracking coordinate system.
        self.payload["viewer"] = {"rotation": "counterclockwise_90"}
        self.reload()
        load_reference(self.config, self.preprocess)
        self.payload["camera"]["crop"] = [0, 0, 300, 240]
        self.reload()
        with self.assertRaisesRegex(ValueError, "不一致"):
            load_reference(self.config, self.preprocess)

    def test_preprocessing_geometry_and_wrong_camera_size(self):
        self.payload["camera"].update(crop=[10, 20, 110, 100], resize=[50, 40], rotation="clockwise_90")
        self.reload()
        self.assertEqual(self.preprocess.output_size, (40, 50))
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[20:100, 10:110, 1] = 255
        processed = self.preprocess(frame)
        self.assertTrue(np.all(processed[..., 1] == 255))
        with self.assertRaisesRegex(ValueError, "实际图像"):
            self.preprocess(np.zeros((480, 640, 3), dtype=np.uint8))

    def test_display_rotation_keeps_tracking_coordinates_unchanged(self):
        points = np.array([[30, 40], [50, 60]], dtype=np.float32)
        rotated = display_points(points, (240, 320, 3), "counterclockwise_90")
        np.testing.assert_array_equal(rotated, [[40, 289], [60, 269]])
        np.testing.assert_array_equal(points, [[30, 40], [50, 60]])

    def test_intrinsics_standard_order_and_reference_change(self):
        calibration = {
            "model": "standard",
            "image_width": 320,
            "image_height": 240,
            "K": [[200, 0, 160], [0, 200, 120], [0, 0, 1]],
            "D": [0, 0, 0, 0, 0],
            "distortion_model": ["k1", "k2", "p1", "p2", "k3"],
        }
        path = self.directory / "intrinsics.yaml"
        path.write_text(yaml.safe_dump(calibration))
        self.payload["intrinsics_path"] = "intrinsics.yaml"
        self.payload["camera"]["undistort"] = True
        self.reload()
        self.save()
        calibration["D"][0] = 0.1
        path.write_text(yaml.safe_dump(calibration))
        self.reload()
        with self.assertRaisesRegex(ValueError, "不一致"):
            load_reference(self.config, self.preprocess)
        calibration["distortion_model"][0:2] = ["k2", "k1"]
        path.write_text(yaml.safe_dump(calibration))
        with self.assertRaisesRegex(ValueError, "OpenCV 顺序"):
            FramePreprocessor(self.config)

    def test_supplied_twenty_marker_single_frame_config_and_rational_calibration(self):
        config = SensorConfig(ROOT / "cfg/sensor/standalone.yaml")
        preprocess = FramePreprocessor(config)
        self.assertEqual(config.num_kpts, 20)
        self.assertEqual(config.data["reference"]["sample_frames"], 1)
        self.assertEqual(preprocess.output_size, (640, 480))
        self.assertEqual(len(preprocess.geometry["D"]), 14)

    def test_detector_roi_and_white_markers(self):
        self.payload["detection"] = {"roi": [0, 0, 90, 240]}
        self.reload()
        detector = make_detector(self.config, self.preprocess)
        self.assertEqual(len(detector(marker_frame())["blobs"]), 3)
        detector = get_default_tacthru_tracker(polarity="white", threshold_mode="binary")
        self.assertEqual(len(detector(255 - marker_frame())["blobs"]), 12)

    def test_camera_read_failure_releases_device(self):
        camera = mock.Mock()
        camera.isOpened.return_value = True
        camera.read.return_value = (False, None)
        camera.get.return_value = 20
        with mock.patch("utils.sensor_io.cv2.VideoCapture", return_value=camera):
            with self.assertRaisesRegex(OSError, "取帧失败"):
                with SensorCamera(self.config) as opened:
                    opened.read()
        camera.release.assert_called_once()

    def test_capture_script_collect_save_then_live_video_record(self):
        # Exercise the real capture state machine while only replacing UI and camera calls.
        capture = load_script("capture_reference")
        camera = mock.MagicMock()
        camera.__enter__.return_value = camera
        camera.read.side_effect = [marker_frame()] * 4
        with (
            mock.patch.object(capture, "SensorCamera", return_value=camera),
            mock.patch.object(capture, "ensure_gui"),
            mock.patch.object(capture.cv2, "imshow"),
            mock.patch.object(capture.cv2, "destroyAllWindows"),
            mock.patch.object(capture.cv2, "getWindowProperty", return_value=1),
            mock.patch.object(capture.cv2, "waitKey", side_effect=[32, -1, -1, ord("s")]),
            mock.patch.object(sys, "argv", ["capture_reference.py", "--config", str(self.config_path)]),
        ):
            capture.main()
        reference, _ = load_reference(self.config, self.preprocess)
        self.assertEqual(reference.shape, (12, 2))
        self.video([marker_frame(), marker_frame(1), np.full((240, 320, 3), 255, np.uint8), marker_frame(2)])
        command = [
            sys.executable,
            str(ROOT / "scripts/sensor_live.py"),
            "--config",
            str(self.config_path),
            "--headless",
            "--record",
            "--max-frames",
            "4",
        ]
        result = subprocess.run(command, cwd=self.directory, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        csv_path = next(self.config.output_dir.glob("*/displacements.csv"))
        with csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 48)
        invalid = [row for row in rows if row["frame"] == "2"]
        self.assertTrue(all(row["valid"] == "0" and row["dx_px"] == "" for row in invalid))
        valid = [row for row in rows if row["frame"] == "3"]
        self.assertTrue(all(row["valid"] == "1" and float(row["dx_px"]) > 0 for row in valid))
        self.assertTrue(csv_path.with_name("metadata.json").exists())

    def test_recorder_closes_and_preserves_reference_ids(self):
        self.save()
        reference, metadata = load_reference(self.config, self.preprocess)
        recorder = DisplacementRecorder(self.config, self.preprocess, reference, metadata)
        tracker = KeypointsKFProcessor(reference, sort_tolerance=None)
        recorder.write(0, 12345, 67890, tracker(marker_frame()))
        recorder.close()
        self.assertTrue(recorder.stream.closed)
        np.testing.assert_array_equal(np.load(recorder.path / "reference_px.npy"), reference)


if __name__ == "__main__":
    unittest.main()
