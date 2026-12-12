import unittest
from collections import defaultdict

import cv2
import numpy as np

from scripts.benchmark_tracking import METHODS, compare_recording, probes, profile_clip, recordings
from scripts.summarize_tracking_benchmark import group_stats, matching_diagnostics, summarize_clip
from utils import proc_utils


class BenchmarkTests(unittest.TestCase):
    def test_real_probes_restore_after_error(self):
        original = cv2.SimpleBlobDetector_create, cv2.cvtColor, proc_utils.match_keypoints
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with probes():
                raise RuntimeError("abort")
        self.assertEqual(original, (cv2.SimpleBlobDetector_create, cv2.cvtColor, proc_utils.match_keypoints))

    def test_midrun_profile_and_digest(self):
        import test_sensor_recording as fixtures
        fixture = fixtures.RecordingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.tracker(fixtures.image(2))
        recorder = fixture.recorder()
        for i in range(6):
            fixture.write(recorder, fixtures.image(3, blank=i == 2), i)
        recorder.close()
        clip = "B01-1"
        root = fixture.folder / "bench"
        compare_recording(recorder.path, root / clip)
        modules = root / "modules"
        modules.mkdir()
        prior = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, prior)
        cv2.setNumThreads(1)
        profile_clip(clip, recorder.path, modules)
        tables = defaultdict(list)
        summarize_clip(root, clip, recorder.path, None, tables)
        self.assertTrue(tables["checks"][0]["profile_digests_equal"])
        for method in METHODS:
            data = {r["stage"]: r for r in tables["modules"] if r["method"] == method}
            self.assertEqual(data["tracking"]["count"], 18)
            self.assertAlmostEqual(sum(r["fraction_of_tracking"] or 0 for r in data.values()), 1)
            self.assertTrue(data["blob"]["mean"] > 0)
            self.assertEqual(data["normalize"]["mean"] == 0, method == "adaptive")
        path = root / clip / "baseline" / "tracks.csv"
        text = path.read_text()
        path.write_text(text.replace(",1,", ",0,", 1))
        with self.assertRaisesRegex(ValueError, "Profile changed"):
            summarize_clip(root, clip, recorder.path, None, defaultdict(list))

    def test_matching_diagnostic_partitions_invalid_and_flags_valid_far_pick(self):
        tables = defaultdict(list)
        centers = np.array([[[10., 0]], [[np.nan, np.nan]], [[10., 0]], [[10., 0]]])
        candidates = [np.array([[10., 0]]), np.empty((0, 2)), np.empty((0, 2)), np.array([[10., 0], [0., 0]])]
        matching_diagnostics({}, {"whole": (0, 4)}, centers, np.zeros_like(centers),
                             np.array([[False], [False], [False], [True]]), candidates, 10, tables)
        result = tables["matching"][0]
        self.assertEqual(result["invalid"], 3)
        for k in ("missing_core_invalid", "no_near_candidate_invalid", "nearest_outside_gate_invalid",
                  "near_available_selected_far"):
            self.assertEqual(result[k], 1)

    def test_registration_and_equal_clip_weight(self):
        self.assertEqual(len({r[1] for r in recordings()}), 23)
        values = [dict(id="LD01-S-1", frames=200, rate=1), dict(id="LD01-S-2", frames=20, rate=0)]
        row = group_stats(values, [], ["rate"])[0]
        self.assertAlmostEqual(row["rate_mean"], 0.5)
        self.assertAlmostEqual(row["rate_sd"], np.sqrt(.5))
