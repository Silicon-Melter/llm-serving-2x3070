# Acceptance test for bank task f04 (peaks), kept outside the repo copy until the run has finished.
from unittest import TestCase
import more_itertools as mi


class PeaksHidden(TestCase):
    def test_cases(self):
        self.assertEqual(list(mi.peaks([1, 3, 2, 4, 1, 5])), [1, 3])
        self.assertEqual(list(mi.peaks([])), [])
        self.assertEqual(list(mi.peaks([5, 1])), [])
        self.assertEqual(list(mi.peaks([3, 2, 1])), [])
        self.assertEqual(list(mi.peaks([1, 2, 2, 1])), [])
        self.assertEqual(list(mi.peaks([0, 1, 0, 1, 0])), [1, 3])
        self.assertEqual(list(mi.peaks(iter('abcba'))), [2])

    def test_lazy(self):
        def source():
            yield from [1, 3, 2, 5, 4]
            raise AssertionError('peaks() read past the item it needed')
        it = mi.peaks(source())
        self.assertEqual(next(it), 1)
        self.assertEqual(next(it), 3)

    def test_exported(self):
        self.assertIn('peaks', mi.more.__all__)
