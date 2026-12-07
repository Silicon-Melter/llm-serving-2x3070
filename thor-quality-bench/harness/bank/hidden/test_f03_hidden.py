# Acceptance test for bank task f03 (merge_intervals), kept outside the repo copy until the run has finished.
from unittest import TestCase
import more_itertools as mi


class MergeIntervalsHidden(TestCase):
    def test_cases(self):
        self.assertEqual(mi.merge_intervals([]), [])
        self.assertEqual(mi.merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]), [(1, 6), (8, 10), (15, 18)])
        self.assertEqual(mi.merge_intervals([(1, 3), (3, 5)]), [(1, 5)])
        self.assertEqual(mi.merge_intervals([(1, 2), (3, 4)]), [(1, 2), (3, 4)])
        self.assertEqual(mi.merge_intervals([(5, 7), (1, 2), (2, 4)]), [(1, 4), (5, 7)])
        self.assertEqual(mi.merge_intervals([(1, 10), (2, 3), (4, 5)]), [(1, 10)])
        self.assertEqual(mi.merge_intervals(iter([[0, 0], [0, 1], [3, 3]])), [(0, 1), (3, 3)])
        self.assertEqual(mi.merge_intervals([(0.5, 1.5), (1.0, 2.0)]), [(0.5, 2.0)])

    def test_bad_interval(self):
        with self.assertRaises(ValueError):
            mi.merge_intervals([(1, 2), (5, 4)])

    def test_exported(self):
        self.assertIn('merge_intervals', mi.more.__all__)
