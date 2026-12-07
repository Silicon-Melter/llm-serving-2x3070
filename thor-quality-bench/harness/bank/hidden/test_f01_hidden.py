# Acceptance test for bank task f01 (drop_last), kept outside the repo copy until the run has finished.
from itertools import islice
from unittest import TestCase
import more_itertools as mi


class DropLastHidden(TestCase):
    def test_cases(self):
        self.assertEqual(list(mi.drop_last('ABCDE', 2)), ['A', 'B', 'C'])
        self.assertEqual(list(mi.drop_last([1, 2, 3])), [1, 2])
        self.assertEqual(list(mi.drop_last([], 3)), [])
        self.assertEqual(list(mi.drop_last([1, 2], 5)), [])
        self.assertEqual(list(mi.drop_last((1, 2, 3), 3)), [])
        self.assertEqual(list(mi.drop_last(iter(range(6)), 0)), [0, 1, 2, 3, 4, 5])
        self.assertEqual(list(mi.drop_last((c for c in 'abcd'))), ['a', 'b', 'c'])

    def test_lazy(self):
        def source():
            yield from range(10)
            raise AssertionError('drop_last() read the whole input')
        self.assertEqual(list(islice(mi.drop_last(source(), 3), 5)), [0, 1, 2, 3, 4])

    def test_negative_n(self):
        with self.assertRaises(ValueError):
            list(mi.drop_last([1, 2], -1))

    def test_exported(self):
        self.assertIn('drop_last', mi.more.__all__)
