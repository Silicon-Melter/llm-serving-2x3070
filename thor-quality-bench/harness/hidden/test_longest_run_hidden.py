# Acceptance test for task 3, kept outside the repo copy until the run has finished.
from unittest import TestCase
import more_itertools as mi


class LongestRunHidden(TestCase):
    def test_cases(self):
        self.assertEqual(mi.longest_run([]), 0)
        self.assertEqual(mi.longest_run([0, 1, 1, 0, 1, 1, 1, 0]), 3)
        self.assertEqual(mi.longest_run([1, 1, 1]), 3)
        self.assertEqual(mi.longest_run([0, 0, 0]), 0)
        self.assertEqual(mi.longest_run(range(10), lambda x: x % 3 != 0), 2)
        self.assertEqual(mi.longest_run(iter([True, False, True, True])), 2)
        self.assertEqual(mi.longest_run('aaXbbbXc', str.islower), 3)
        self.assertEqual(mi.longest_run((x for x in [5, 0, 7, 8, 9, 0]), pred=bool), 3)

    def test_exported(self):
        self.assertIn('longest_run', mi.more.__all__)
