import unittest

from scripts.summarize_adaptive_reviews import paired_labels


class PairedHumanReviewTests(unittest.TestCase):
    def row(self, frame, marker, label, phase='干扰1'):
        return dict(record_index=frame, marker_id=marker, label=label, phase=phase)

    def test_pair_by_identity_not_row_order_and_keep_regressions(self):
        old = [self.row(1, 0, 'missed'), self.row(1, 1, 'correct'), self.row(3, 0, 'missed')]
        new = [self.row(3, 0, 'missed'), self.row(1, 1, 'wrong'), self.row(1, 0, 'correct')]
        self.assertEqual(paired_labels(old, new), {
            'missed -> correct': 1, 'correct -> wrong': 1, 'missed -> missed': 1})

    def test_reject_different_frames_phases_and_duplicate_points(self):
        old = [self.row(1, 0, 'correct')]
        for new in ([self.row(2, 0, 'correct')], [self.row(1, 0, 'correct', '干扰前')], old * 2):
            with self.assertRaises(ValueError):
                paired_labels(old, new)


if __name__ == '__main__':
    unittest.main()
