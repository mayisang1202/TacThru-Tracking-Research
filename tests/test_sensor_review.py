import hashlib
import csv
import json
import threading
import unittest
from http.server import HTTPServer
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np

from scripts.review_recording import ReviewImages, handler_for
from utils.sensor_review import ReviewSession, make_phases, metrics, visual_phase_plan


class ReviewTests(unittest.TestCase):
    def setUp(self):
        import test_sensor_recording as fixtures
        self.fixture = fixtures.RecordingTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        recorder = self.fixture.recorder()
        for i in range(12):
            self.fixture.write(recorder, fixtures.image(blank=i == 4), i)
            if i in (2, 6):
                with mock.patch('utils.sensor_recording.time.monotonic_ns', return_value=20000000000 + i*40000000 + 10000000):
                    recorder.mark_event('interference_start' if i == 2 else 'interference_end')
        recorder.close()
        self.recording = recorder.path
        self.output = self.fixture.folder / 'review'

    def test_centers_distance_denominators_resume_and_completion(self):
        session = ReviewSession(self.recording, self.output, frames=[0, 4], require_centers=True)
        for i in (0, 4):
            for j in range(20):
                session.annotate(i, j, 'invisible')
        session.annotate(0, 0, 'wrong')
        session.annotate(0, 1, 'correct')
        session.annotate(4, 0, 'missed')
        self.assertEqual(session.report()['status'], 'complete')
        self.assertFalse(session.report()['review_complete'])
        row = session.tracks[0]
        center = [float(row['x_px']) + 3, float(row['y_px']) + 4]
        session.annotate_center(0, 0, center)
        row = session.tracks[1]
        session.annotate_center(0, 1, [float(row['x_px']), float(row['y_px'])])
        session.annotate_center(4, 0, center)
        loc = session.report()['localization']['sample_overall']
        self.assertEqual(loc['centered_points'], 3)
        self.assertEqual(loc['invalid_with_center'], 1)
        self.assertEqual(loc['current_valid']['count'], 2)
        self.assertAlmostEqual(loc['current_valid']['mean_px'], 2.5)
        self.assertAlmostEqual(loc['current_valid']['rmse_px'], np.sqrt(12.5))
        self.assertTrue(session.report()['review_complete'])
        rows = session.rows()
        self.assertEqual(rows[0]['error_dx_px'], -3)
        self.assertEqual(rows[0]['error_dy_px'], -4)
        self.assertIsNone(rows[20]['error_px'])
        self.assertIsNotNone(rows[20]['invalid_held_distance_px'])
        resumed = ReviewSession(self.recording, self.output)
        self.assertEqual(resumed.state, session.state)
        resumed.annotate_center(0, 0, None)
        self.assertFalse(resumed.report()['review_complete'])
        resumed.annotate(4, 0, 'unsure')
        self.assertNotIn('4:0', resumed.state['centers'])
        for bad in ([float('nan'), 1], [-1, 1], [640, 0], [True, 2], [1], 'bad'):
            with self.assertRaises(ValueError):
                resumed.annotate_center(0, 0, bad)
        with self.assertRaises(ValueError):
            resumed.annotate_center(4, 0, [10, 10])
        with self.assertRaises(ValueError):
            resumed.annotate_center(1, 0, [10, 10])

    def test_derived_outputs_reuse_exact_plan_but_preserve_original_labels(self):
        from scripts.compare_adaptive_recording import compare_recording
        original = ReviewSession(self.recording, self.output, frames=[0, 4, 8])
        original.annotate(0, 0, 'correct')
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.output.iterdir()}
        comparison = self.fixture.folder / 'comparison'
        compare_recording(self.recording, comparison, repeats=1)
        predictions = comparison / 'adaptive'
        output = self.fixture.folder / 'new_review'
        session = ReviewSession(self.recording, output, predictions=predictions,
                                sample_plan=original.state_path, require_centers=True)
        self.assertEqual(session.state['plan'], original.state['plan'])
        self.assertEqual(session.state['labels'], {})
        self.assertEqual(session.state['centers'], {})
        with (predictions / 'tracks.csv').open() as stream:
            self.assertEqual(session.tracks, list(csv.DictReader(stream)))
        self.assertEqual(session.prediction_source['method'], 'adaptive')
        self.assertNotEqual(session.state['fingerprint'], original.state['fingerprint'])
        session.annotate(0, 0, 'correct')
        session.annotate_center(0, 0, [40., 35.])
        resumed = ReviewSession(self.recording, output, predictions=predictions, sample_plan=original.state_path)
        self.assertEqual(resumed.state, session.state)
        self.assertEqual(hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.output.iterdir()})
        with self.assertRaises(ValueError):
            ReviewSession(self.recording, self.output, predictions=predictions)
        with self.assertRaises(ValueError):
            ReviewSession(self.recording, output)
        tracks_path = predictions / 'tracks.csv'
        text = tracks_path.read_text()
        tracks_path.write_text(text.replace('0,0,', '999,0,', 1))
        with self.assertRaisesRegex(ValueError, '不合法'):
            ReviewSession(self.recording, output, predictions=predictions)

    def test_phase_sampling_determinism_and_resume(self):
        first = ReviewSession(self.recording, self.output, per_phase=2, seed=1)
        second = ReviewSession(self.recording, self.fixture.folder / 'second', per_phase=2, seed=1)
        self.assertEqual(first.state['plan']['selected'], second.state['plan']['selected'])
        self.assertEqual(len(first.state['plan']['selected']), 6)
        self.assertEqual(first.state['plan']['population_frames_by_phase'], {'干扰前': 3, '干扰1': 4, '干扰1结束后': 5})
        i = first.state['plan']['selected'][0]
        first.annotate(i, 0, 'unsure')
        resumed = ReviewSession(self.recording, self.output)
        self.assertEqual(resumed.state['labels'][f'{i}:0'], 'unsure')
        resumed.annotate(i, 0, None)
        self.assertNotIn(f'{i}:0', resumed.state['labels'])
        with self.assertRaisesRegex(ValueError, '计划'):
            ReviewSession(self.recording, self.output, per_phase=3)

    def test_visual_boundaries_override_keypresses_and_resume_without_mutating_source(self):
        original_events = (self.recording / 'events.csv').read_bytes()
        spec = {'version': 1, 'recording': self.recording.name,
                'frames_csv_sha256': hashlib.sha256((self.recording / 'frames.csv').read_bytes()).hexdigest(),
                'start_index': 2, 'end_index': 9, 'phase_counts': [1, 3, 2],
                'definition': 'Test independently inspected image boundaries'}
        session = ReviewSession(self.recording, self.output, phase_spec=spec)
        plan = session.state['plan']
        self.assertEqual(plan['phase_by_frame'][1:3], ['干扰前', '干扰1'])
        self.assertEqual(plan['phase_by_frame'][8:10], ['干扰1', '干扰1结束后'])
        self.assertEqual(plan['population_frames_by_phase'], {'干扰前': 2, '干扰1': 7, '干扰1结束后': 3})
        self.assertEqual([session.report()['by_phase'][p]['sampled_point_frames']
                          for p in ['干扰前', '干扰1', '干扰1结束后']], [20, 60, 40])
        i = plan['selected'][0]
        session.annotate(i, 0, 'unsure')
        resumed = ReviewSession(self.recording, self.output)
        self.assertEqual(resumed.state, session.state)
        self.assertEqual((self.recording / 'events.csv').read_bytes(), original_events)
        self.assertIn('图像边界', (self.output / 'report.txt').read_text())
        with self.assertRaisesRegex(ValueError, '边界计划'):
            ReviewSession(self.recording, self.output, phase_spec={**spec, 'end_index': 8})
        with self.assertRaisesRegex(ValueError, '不匹配'):
            ReviewSession(self.recording, self.fixture.folder / 'wrong_recording',
                          phase_spec={**spec, 'recording': 'different'})
        with self.assertRaisesRegex(ValueError, '不能'):
            ReviewSession(self.recording, self.fixture.folder / 'conflict', phase_spec=spec, frames=[0])

    def test_time_strata_cover_corrected_phases_and_reject_empty_bins(self):
        frames = [{'monotonic_ns': str(i * 60000000 + (i % 3) * 1000000)} for i in range(100)]
        spec = {'version': 1, 'start_index': 20, 'end_index': 80,
                'phase_counts': [5, 20, 5], 'definition': 'Visible intervention'}
        names, pools, selected, bins = visual_phase_plan(frames, spec, 42)
        self.assertEqual(len(set(selected)), 30)
        self.assertEqual([sum(i in pool for i in selected) for pool in pools.values()], [5, 20, 5])
        self.assertEqual(selected, visual_phase_plan(frames, spec, 42)[2])
        for bucket in bins:
            self.assertEqual(names[bucket['record_index']], bucket['phase'])
            time = int(frames[bucket['record_index']]['monotonic_ns']) / 1e9
            self.assertTrue(bucket['start_s'] <= time < bucket['end_s'])
        for change in [{'start_index': 0}, {'end_index': 100}, {'start_index': True}, {'phase_counts': [5, 0, 5]}]:
            with self.assertRaises(ValueError):
                visual_phase_plan(frames, {**spec, **change}, 42)
        with self.assertRaisesRegex(ValueError, '无帧'):
            visual_phase_plan(frames, {**spec, 'phase_counts': [30, 20, 5]}, 42)

    def test_classification_denominators_and_completion(self):
        session = ReviewSession(self.recording, self.output, frames=[0, 4, 8])
        self.assertEqual(session.report()['status'], 'in_progress')
        self.assertEqual(session.report()['correct_rate_drop_from_baseline_percentage_points'], {})
        with self.assertRaises(ValueError):
            session.annotate(0, 0, 'missed')
        with self.assertRaises(ValueError):
            session.annotate(4, 0, 'correct')
        with self.assertRaises(ValueError):
            session.annotate(1, 0, 'correct')
        for i in [0, 4, 8]:
            for j in range(20):
                session.annotate(i, j, 'missed' if i == 4 else 'correct')
        session.annotate(0, 0, 'wrong')
        session.annotate(0, 1, 'invisible')
        session.annotate(0, 2, 'unsure')
        report = session.report()
        self.assertEqual(report['status'], 'complete')
        before = report['by_phase']['干扰前']
        self.assertEqual(before['eligible_visible_point_frames'], 18)
        self.assertAlmostEqual(before['correct_tracking_rate'], 17/18)
        self.assertAlmostEqual(before['wrong_tracking_rate'], 1/18)
        self.assertEqual(before['invisible_but_program_valid_rate'], 1)
        self.assertEqual(report['by_phase']['干扰1']['missed_tracking_rate'], 1)
        self.assertAlmostEqual(report['correct_rate_drop_from_baseline_percentage_points']['干扰1'], 100*17/18)
        self.assertEqual(json.loads((self.output/'report.json').read_text())['status'], 'complete')
        self.assertIn('已完成', (self.output/'report.txt').read_text())
        self.assertEqual(len((self.output/'annotations.csv').read_text().splitlines()), 61)
        excluded = metrics([{'label': 'invisible', 'valid': False}, {'label': 'unsure', 'valid': True}])
        self.assertIsNone(excluded['correct_tracking_rate'])
        self.assertIsNone(excluded['correct_among_judged_visible_valid_outputs'])

    def test_originals_unchanged_and_preprocessed_images(self):
        def hashes():
            return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.recording.rglob('*') if p.is_file()}
        before = hashes()
        session = ReviewSession(self.recording, self.output, frames=[0])
        images = ReviewImages(session)
        decoded = cv2.imdecode(np.frombuffer(images.png(0), np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imread(str(self.recording/'raw/00000000.png'))
        np.testing.assert_array_equal(decoded, self.fixture.preprocess(raw))
        self.assertEqual(images.png(), (self.recording/'reference.png').read_bytes())
        session.annotate(0, 0, 'wrong')
        self.assertEqual(before, hashes())
        with self.assertRaises(ValueError):
            ReviewSession(self.recording, self.recording/'review')
        with self.assertRaises(ValueError):
            ReviewSession(self.recording, self.fixture.folder/'bad', frames=[100])
        with self.assertRaises(ValueError):
            ReviewSession(self.recording, self.fixture.folder/'bad', start_seconds=100)
        state = json.loads((self.output/'annotations.json').read_text())
        state['fingerprint'] = 'wrong'
        (self.output/'annotations.json').write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, '校验'):
            ReviewSession(self.recording, self.output)

    def test_http_ui_images_save_and_reject_context_annotations(self):
        session = ReviewSession(self.recording, self.output, frames=[0])
        server = HTTPServer(('127.0.0.1', 0), handler_for(session, ReviewImages(session), 'test-token'))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        base = f'http://127.0.0.1:{server.server_port}/test-token/'
        with urlopen(base) as response:
            self.assertIn('Marker 人工核对', response.read().decode())
        with urlopen(base+'state') as response:
            self.assertEqual(json.load(response)['markers'], 20)
        with urlopen(base+'image?index=1') as response:
            self.assertTrue(response.read().startswith(b'\x89PNG'))
        request = Request(base+'label', data=json.dumps({'frame': 0, 'marker': 0, 'label': 'correct'}).encode(),
                          headers={'Content-Type': 'application/json'})
        with urlopen(request) as response:
            self.assertEqual(json.load(response)['labels']['0:0'], 'correct')
        with urlopen(Request(base+'center', data=json.dumps({'frame': 0, 'marker': 0, 'center': [40., 35.]}).encode())) as response:
            payload = json.load(response)
            self.assertEqual(payload['centers']['0:0'], [40., 35.])
            self.assertEqual(payload['report']['localization']['sample_overall']['current_valid']['count'], 1)
        for body in ({'frame': 1, 'marker': 0, 'center': [1, 2]},
                     {'frame': 0, 'marker': 0, 'center': [-1, 2]}):
            with self.assertRaises(HTTPError):
                urlopen(Request(base+'center', data=json.dumps(body).encode()))
        for body in ({'frame': 1, 'marker': 0, 'label': 'correct'}, {'frame': 0, 'marker': 0, 'label': 'bad'}):
            with self.assertRaises(HTTPError):
                urlopen(Request(base+'label', data=json.dumps(body).encode()))
        with self.assertRaises(HTTPError):
            urlopen(Request(base+'label', data=request.data, headers={'Origin': 'http://other.example'}))
        self.assertEqual(session.state['labels'], {'0:0': 'correct'})

    def test_empty_no_event_and_multiple_interference_phases(self):
        frames = [{'monotonic_ns': str(i*1000000000)} for i in range(8)]
        _, pools = make_phases(frames, [], 2)
        self.assertEqual(pools, {'全段（无事件）': list(range(2, 8))})
        events = [{'record_index': str(i), 'event_monotonic_ns': str(i*1000000000+1), 'label': label}
                  for i, label in [(0,'interference_start'), (2,'interference_end'), (4,'interference_start')]]
        names, _ = make_phases(frames, events)
        self.assertEqual(names, ['干扰前','干扰1','干扰1','干扰1结束后','干扰1结束后','干扰2','干扰2','干扰2'])


if __name__ == '__main__':
    unittest.main()
