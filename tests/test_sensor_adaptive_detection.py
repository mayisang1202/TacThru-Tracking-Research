import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from scripts.compare_adaptive_recording import compare_recording, replay_difference, window_summary
from utils.proc_utils import get_default_tacthru_tracker, keypoints_to_array
from utils.sensor_adaptive_detection import make_adaptive_detector


class AdaptiveDetectorTests(unittest.TestCase):
    def setup_detector(self, roi=None, **kwargs):
        options = dict(polarity="black", min_area=30, max_area=400, min_distance=.5,
                       min_circularity=None, min_inertia_ratio=.1, roi=roi)
        preprocessor = SimpleNamespace(valid_mask=np.full((180, 220), 255, np.uint8), output_size=(220, 180))
        return make_adaptive_detector(SimpleNamespace(data={"detection": options}), preprocessor, **kwargs)

    def test_detects_known_centers_across_shading_not_just_more_candidates(self):
        frame = np.repeat(np.linspace(100, 250, 220, dtype=np.uint8)[None, :, None], 180, axis=0)
        frame = np.repeat(frame, 3, axis=2)
        points = np.array([(x, y) for y in (30, 70, 110, 150) for x in (30, 70, 110, 150, 190)])
        for x, y in points:
            cv2.circle(frame, (int(x), int(y)), 4, (0, 0, 0), -1)
        original = frame.copy()
        baseline = get_default_tacthru_tracker()(frame)
        adaptive = self.setup_detector()(frame)
        detections = keypoints_to_array(adaptive["blobs"])
        self.assertLess(len(baseline["blobs"]), 20)
        self.assertEqual(len(detections), 20)
        distances = np.linalg.norm(points[:, None, :] - detections[None, :, :], axis=2)
        self.assertTrue((distances.min(axis=1) < .5).all())
        self.assertEqual(len(set(distances.argmin(axis=1))), 20)
        np.testing.assert_array_equal(frame, original)
        self.assertLessEqual(set(np.unique(adaptive["thres"])), {0, 255})

    def test_blank_image_and_roi_do_not_invent_marker_locations(self):
        for brightness in (0, 100, 255):
            result = self.setup_detector()(np.full((180, 220, 3), brightness, np.uint8))
            self.assertEqual(len(result["blobs"]), 0)
        frame = np.full((180, 220, 3), 240, np.uint8)
        for center in [(40, 80), (160, 80)]:
            cv2.circle(frame, center, 5, (0, 0, 0), -1)
        result = self.setup_detector(roi=[120, 0, 220, 180])(frame)
        centers = keypoints_to_array(result["blobs"])
        self.assertEqual(len(centers), 1)
        np.testing.assert_allclose(centers[0], [160, 80], atol=.5)
        self.assertTrue((result["thres"][:, :120] == 255).all())

    def test_invalid_parameters_rejected(self):
        for block in (1, 2, 30, 31.0, True):
            with self.assertRaises(ValueError):
                self.setup_detector(block_size=block)
        for value in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                self.setup_detector(c=value)
        with self.assertRaises(ValueError):
            self.setup_detector()(np.zeros((180, 220), np.uint8))

    def test_half_open_window_uses_full_trajectory_outputs(self):
        results = [{"valid": np.array(v, bool)} for v in [(1, 1), (0, 1), (0, 0), (1, 1)]]
        result = window_summary(results, np.array([0., 1., 2., 3.]), 1., 3.)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["first_record_index"], 1)
        self.assertEqual(result["program_valid_rate"], .25)
        self.assertTrue(result["any_marker_invalid"]["loss_episodes"][0]["open_at_recording_end"])
        with self.assertRaises(ValueError):
            window_summary(results, np.array([0., 1., 2., 3.]), 4., 5.)


class AdaptiveComparisonIntegrationTests(unittest.TestCase):
    def test_coordinate_audit_does_not_hide_validity_or_count_changes(self):
        result = {"marker": np.array([[1.01, 2.]]), "valid": np.array([True]),
                  "all_kpts": np.array([[1., 2.]])}
        delta = replay_difference(result, np.array([[1., 2.]]), np.array([True]),
                                  result["all_kpts"], "test")
        self.assertFalse(delta["marker"]["matches_atol_1e_4"])
        self.assertAlmostEqual(delta["marker"]["max_point_distance_px"], .01)
        with self.assertRaises(AssertionError):
            replay_difference(result, result["marker"], np.array([False]), result["all_kpts"], "test")
        with self.assertRaises(ValueError):
            replay_difference(result, result["marker"], result["valid"], np.empty((0, 2)), "test")

    def test_replay_saved_midrun_state_preserves_input_and_refuses_overwrite(self):
        import test_sensor_recording as fixtures
        fixture = fixtures.RecordingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for _ in range(8):
            fixture.tracker(fixtures.image(2))
        recorder = fixture.recorder()
        for i in range(8):
            frame = fixtures.image(3, blank=i == 6)
            if i in (2, 3, 4):
                frame[:, 110:] = (frame[:, 110:] * .55).astype(np.uint8)
            fixture.write(recorder, frame, i)
        recorder.close()
        def hashes():
            return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in recorder.path.rglob("*") if p.is_file()}
        before = hashes()
        output = fixture.folder / "comparison"
        threads = cv2.getNumThreads()
        spec = dict(version=1, recording=recorder.path.name, start_index=2, end_index=5,
                    definition="Synthetic shading, independent of tracking results",
                    frames_csv_sha256=hashlib.sha256((recorder.path / "frames.csv").read_bytes()).hexdigest(),
                    original_events_sha256=hashlib.sha256((recorder.path / "events.csv").read_bytes()).hexdigest())
        report = compare_recording(recorder.path, output, repeats=2, windows=[("shaded", .08, .20)],
                                   phase_spec=spec, audit_coordinate_drift=True)
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertTrue(report["baseline_replay_matches_recording"])
        self.assertTrue(report["repeat_outputs_consistent"])
        base, new = (report["methods"][name] for name in ("baseline", "adaptive"))
        self.assertGreater(new["windows"]["shaded"]["program_valid_rate"],
                           base["windows"]["shaded"]["program_valid_rate"])
        self.assertLess(new["program_valid_rate"], 1)  # blank frame must stay lost
        self.assertNotIn("performance", new)  # no recorded timings mislabelled as new-method timings
        self.assertEqual(new["offline_tracking_ms"]["count"], 16)
        self.assertEqual(new["phases"]["intervention"]["frames"], 3)
        self.assertEqual(new["phases"]["after"]["start_record_index"], 5)
        self.assertEqual(sum(p["frames"] for p in new["phases"].values()), 8)
        self.assertNotIn("performance", new["phases"]["intervention"])
        self.assertEqual(report["visual_phase_spec"], spec)
        self.assertTrue(report["baseline_replay_audit"]["valid_flags_match_recording"])
        self.assertEqual(before, hashes())
        saved = (output / "comparison.json").read_bytes()
        with self.assertRaises(ValueError):
            compare_recording(recorder.path, output)
        self.assertEqual((output / "comparison.json").read_bytes(), saved)
        with self.assertRaises(ValueError):
            compare_recording(recorder.path, recorder.path / "invalid_output")
        with self.assertRaises(ValueError):
            compare_recording(recorder.path, fixture.folder / "empty_window", windows=[("bad", 9, 10)])
        self.assertFalse((fixture.folder / "empty_window").exists())
        with self.assertRaises(ValueError):
            compare_recording(recorder.path, fixture.folder / "wrong_spec", phase_spec={**spec, "recording": "wrong"})
        self.assertFalse((fixture.folder / "wrong_spec").exists())


if __name__ == "__main__":
    unittest.main()
