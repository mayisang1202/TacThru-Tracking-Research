import unittest

import numpy as np

from utils.experiment_metrics import recovery_after_boundary, recorded_window


class ExperimentMetricsTests(unittest.TestCase):
    def test_recovery_includes_first_post_frame_and_reports_recurrence(self):
        times = np.arange(12, dtype=np.int64) * 100000000
        valid = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1], bool)
        result = recovery_after_boundary(valid, times, 2, 4, 3)
        self.assertEqual(result['onset_record_index'], 4)
        self.assertEqual(result['onset_latency_s'], 0)
        self.assertEqual(result['confirmation_latency_s'], .2)
        self.assertFalse(result['sustained_to_recording_end'])
        self.assertEqual(result['final_sustained_onset_latency_s'], .4)

    def test_no_failure_and_short_or_censored_recovery_are_not_zero(self):
        times = np.arange(8, dtype=np.int64) * 100000000
        result = recovery_after_boundary(np.ones(8, bool), times, 2, 4)
        self.assertEqual(result['status'], 'no_failure_observed_during_intervention')
        self.assertIsNone(result['onset_latency_s'])
        for valid in ([1, 1, 0, 0, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 0, 0]):
            result = recovery_after_boundary(valid, times, 2, 4)
            self.assertEqual(result['status'], 'not_observed')
            self.assertIsNone(result['onset_latency_s'])

    def test_phase_losses_use_global_indices_and_do_not_cross_window_end(self):
        frames, tracks = [], []
        for i, valid in enumerate([1, 0, 0, 0, 1, 1]):
            frames.append(dict(monotonic_ns=str(i * 100000000), elapsed_s=str(i / 10),
                               candidate_count=str(valid), preprocess_ms='1', tracking_ms='2',
                               processing_ms='3', write_ms='4'))
            tracks.append(dict(valid=str(valid), x_px=str(i), y_px='0'))
        report = recorded_window(frames, tracks, 1, 10, [[0, 0]], 2, 4)
        loss = report['any_marker_invalid']['loss_episodes'][0]
        self.assertEqual(loss['start_record_index'], 2)
        self.assertEqual(loss['last_invalid_record_index'], 3)
        self.assertTrue(loss['starts_at_window_boundary'])
        self.assertTrue(loss['open_at_window_end'])
        self.assertIsNone(loss['recovered_record_index'])
        self.assertAlmostEqual(loss['observed_duration_s'], .1)
        self.assertEqual(report['valid_displacement_from_reference_px']['count'], 0)


if __name__ == '__main__':
    unittest.main()
