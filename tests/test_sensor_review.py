import hashlib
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
from utils.sensor_review import ReviewSession, make_phases, metrics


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
