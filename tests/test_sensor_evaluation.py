import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

from utils.sensor_evaluation import evaluate_tables, loss_episodes, recovery_metrics, stationary_metrics


class MetricTests(unittest.TestCase):
    def test_loss_uses_actual_timestamps_and_marks_boundaries(self):
        runs = loss_episodes([False, False, True, False], np.array([0, .1, .4, .9]))
        self.assertEqual([r['invalid_frames'] for r in runs], [2, 1])
        self.assertAlmostEqual(runs[0]['observed_duration_s'], .4)
        self.assertTrue(runs[0]['starts_at_recording_boundary'])
        self.assertEqual(runs[0]['recovered_record_index'], 2)
        self.assertTrue(runs[1]['open_at_recording_end'])
        self.assertIsNone(runs[1]['recovered_record_index'])
        self.assertEqual(runs[1]['observed_duration_s'], 0)
        self.assertEqual(loss_episodes([True], np.array([0.])), [])

    @staticmethod
    def event(label, index, ns):
        return {'label': 'interference_' + label, 'record_index': str(index), 'event_monotonic_ns': str(ns)}

    def test_recovery_after_keypress_requires_stable_run(self):
        times = np.arange(8, dtype=np.int64) * 1000000000
        valid = np.array([[1, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1], [1, 1], [1, 1]], bool)
        events = [self.event('start', 0, 10), self.event('end', 1, 1500000000)]
        report, warnings = recovery_metrics(events, valid, times, 3)
        result = report[0]['all_markers']
        self.assertEqual(result['onset_record_index'], 4)
        self.assertEqual(result['confirmed_record_index'], 6)
        self.assertAlmostEqual(result['onset_latency_s'], 2.5)
        self.assertAlmostEqual(result['confirmation_latency_s'], 4.5)
        self.assertEqual(warnings, [])
        self.assertEqual(report[0]['per_marker'][1]['onset_record_index'], 3)

    def test_next_interference_bounds_recovery_and_incomplete_event_warns(self):
        times = np.arange(6, dtype=np.int64) * 1000000000
        events = [self.event('start', 0, 10), self.event('end', 1, 1500000000),
                  self.event('start', 3, 3500000000)]
        result, warnings = recovery_metrics(events, np.ones((6, 2), bool), times, 3)
        self.assertEqual(result[0]['all_markers']['status'], 'not_observed')
        self.assertEqual(result[0]['all_markers']['available_frames'], 2)
        self.assertIsNone(result[0]['all_markers']['onset_latency_s'])
        self.assertTrue(warnings)
        with self.assertRaisesRegex(ValueError, '缺少'):
            recovery_metrics(events[1:2], np.ones((6, 2), bool), times, 3)
        with self.assertRaisesRegex(ValueError, '重复'):
            recovery_metrics([events[0], events[2]], np.ones((6, 2), bool), times, 3)
        with self.assertRaisesRegex(ValueError, '时间'):
            recovery_metrics([self.event('start', 2, 10)], np.ones((6, 2), bool), times, 3)

    def test_stationary_excludes_invalid_held_positions_and_gap_steps(self):
        times = np.arange(5, dtype=float)
        valid = np.array([[1, 0], [1, 0], [0, 0], [1, 0], [1, 0]], bool)
        points = np.array([[[0, 0], [1, 1]], [[2, 0], [1, 1]], [[999, 999], [1, 1]],
                           [[4, 0], [1, 1]], [[6, 0], [1, 1]]], float)
        result = stationary_metrics([(0, 4)], times, valid, points)[0]
        first, missing = result['per_marker']
        self.assertEqual(result['frames'], 4)
        self.assertEqual(first['valid_samples'], 3)
        self.assertAlmostEqual(first['position_rms_about_mean_px'], np.sqrt(8 / 3))
        self.assertEqual(first['consecutive_valid_step_px']['count'], 1)
        self.assertEqual(first['consecutive_valid_step_px']['mean'], 2)
        self.assertIsNone(missing['position_rms_about_mean_px'])
        self.assertEqual(missing['program_valid_rate'], 0)
        for window in [(0, 10), (2, 1), (0, float('nan')), (0, .1)]:
            with self.assertRaises(ValueError):
                stationary_metrics([window], times, valid, points)

    def test_rates_and_timings_have_known_denominators(self):
        frames = [{'monotonic_ns': str(ns), 'candidate_count': str(count),
                   'preprocess_ms': '1', 'tracking_ms': '3', 'processing_ms': '4', 'write_ms': str(write)}
                  for ns, count, write in [(0, 2, 10), (100000000, 0, 50), (400000000, 3, 100)]]
        tracks = [{'valid': str(v), 'x_px': '0', 'y_px': '0'} for v in [1, 1, 0, 0, 1, 0]]
        result = evaluate_tables(frames, tracks, [], 2, 20)
        self.assertAlmostEqual(result['program_valid_rate'], .5)
        self.assertAlmostEqual(result['all_markers_valid_frame_rate'], 1 / 3)
        self.assertAlmostEqual(result['no_markers_valid_frame_rate'], 1 / 3)
        self.assertEqual(result['performance']['host_read_fps'], 5)
        self.assertEqual(result['performance']['read_interval_ms']['mean'], 200)
        self.assertAlmostEqual(result['performance']['write_over_configured_period_frame_rate'], 1 / 3)
        self.assertAlmostEqual(result['candidates']['above_reference_count_frame_rate'], 1 / 3)
        self.assertEqual(result['stationary'], [])
        json.dumps(result, allow_nan=False)
        single = evaluate_tables(frames[:1], tracks[:2], [], 2, 20)
        self.assertIsNone(single['performance']['host_read_fps'])
        self.assertIsNone(single['performance']['read_interval_ms']['p95'])
        equal = [dict(f, monotonic_ns='0') for f in frames]
        self.assertIsNone(evaluate_tables(equal, tracks, [], 2, 20)['performance']['host_read_fps'])
        with self.assertRaises(ValueError):
            evaluate_tables(frames, tracks, [], 2, 20, stable_frames=0)


class EvaluationIntegrationTests(unittest.TestCase):
    def test_record_replay_evaluate_cli_and_preserve_input(self):
        # Reuse the recorder fixture, without inheriting its unrelated test methods.
        import test_sensor_recording as fixtures
        fixture = fixtures.RecordingTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        recorder = fixture.recorder()
        for i in range(8):
            fixture.write(recorder, fixtures.image(blank=i in (2, 3)), i)
        recorder.close()
        def hashes():
            return {str(p.relative_to(recorder.path)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in recorder.path.rglob('*') if p.is_file()}
        original = hashes()
        output = fixture.folder / 'report.json'
        root = Path(__file__).resolve().parents[1]
        command = [sys.executable, str(root / 'scripts/evaluate_recording.py'), str(recorder.path),
                   '--replay', '--stationary', '0', '0.2', '--output', str(output)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        self.assertTrue(report['integrity_passed'])
        self.assertTrue(report['replay_matches'])
        self.assertAlmostEqual(report['program_valid_rate'], .75)
        self.assertEqual(report['any_marker_invalid']['longest_invalid_run_frames'], 2)
        saved = output.read_bytes()
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(output.read_bytes(), saved)
        command[-1] = str(recorder.path / 'report.json')
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(original, hashes())
        (recorder.path / 'raw/00000000.png').write_bytes(b'broken')
        from scripts.evaluate_recording import evaluate_recording
        with self.assertRaisesRegex(ValueError, 'checksum'):
            evaluate_recording(recorder.path)


if __name__ == '__main__':
    unittest.main()
