# Acceptance test for bank task f05 (nth_occurrence), kept outside the repo copy until the run has finished.
from unittest import TestCase
import more_itertools as mi


class NthOccurrenceHidden(TestCase):
    def test_cases(self):
        self.assertEqual(mi.nth_occurrence('abcabc', 'b'), 1)
        self.assertEqual(mi.nth_occurrence('abcabc', 'b', 2), 4)
        self.assertIsNone(mi.nth_occurrence('abc', 'b', 2, default=None))
        self.assertEqual(mi.nth_occurrence([], 1, default=-1), -1)
        it = iter([5, 0, 5, 7, 8])
        self.assertEqual(mi.nth_occurrence(it, 5, 2), 2)
        self.assertEqual(next(it), 7)

    def test_errors(self):
        with self.assertRaises(ValueError):
            mi.nth_occurrence('abc', 'b', 2)
        with self.assertRaises(ValueError):
            mi.nth_occurrence('abc', 'a', 0)
        with self.assertRaises(ValueError):
            mi.nth_occurrence('abc', 'a', 0, default=None)

    def test_exported(self):
        self.assertIn('nth_occurrence', mi.more.__all__)
