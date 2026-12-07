# Acceptance test for bank task f02 (run_spans), kept outside the repo copy until the run has finished.
from unittest import TestCase
import more_itertools as mi


class RunSpansHidden(TestCase):
    def test_cases(self):
        self.assertEqual(list(mi.run_spans('aaabcc')), [('a', 0, 3), ('b', 3, 4), ('c', 4, 6)])
        self.assertEqual(list(mi.run_spans([])), [])
        self.assertEqual(list(mi.run_spans([7])), [(7, 0, 1)])
        self.assertEqual(list(mi.run_spans(iter([1, 1, 2, 1]))), [(1, 0, 2), (2, 2, 3), (1, 3, 4)])
        self.assertEqual(list(mi.run_spans('aAbBa', key=str.lower)), [('a', 0, 2), ('b', 2, 4), ('a', 4, 5)])
        self.assertEqual(list(mi.run_spans(range(5), lambda x: x // 2)), [(0, 0, 2), (1, 2, 4), (2, 4, 5)])
        self.assertEqual(list(mi.run_spans(x for x in [True, True, False])), [(True, 0, 2), (False, 2, 3)])

    def test_exported(self):
        self.assertIn('run_spans', mi.more.__all__)
