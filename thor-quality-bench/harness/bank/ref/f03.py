# Reference implementation for bank task f03 (merge_intervals). Appended to more_itertools/more.py
# only during bank validation; uses only builtins.


def merge_intervals(intervals):
    """Merge overlapping or touching ``(start, end)`` intervals.

    *intervals* is an iterable of ``(start, end)`` pairs with
    ``start <= end``, in any order. Returns a list of ``(start, end)``
    tuples sorted by *start*, where intervals that overlap or touch (the
    later start is less than or equal to the current end) are merged:

        >>> merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)])
        [(1, 6), (8, 10), (15, 18)]
        >>> merge_intervals([(1, 3), (3, 5)])
        [(1, 5)]
        >>> merge_intervals([(1, 2), (3, 4)])
        [(1, 2), (3, 4)]

    An empty input returns ``[]``. A pair with ``start > end`` raises
    ``ValueError``.

    """
    pairs = []
    for start, end in intervals:
        if start > end:
            raise ValueError(f'interval start {start!r} is after end {end!r}')
        pairs.append((start, end))
    pairs.sort()

    merged = []
    for start, end in pairs:
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged
