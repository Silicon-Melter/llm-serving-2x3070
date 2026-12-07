# Reference implementation for bank task f04 (peaks). Appended to more_itertools/more.py only
# during bank validation; uses names more.py already imports (_marker).


def peaks(iterable):
    """Yield the index of each item of *iterable* that is strictly greater
    than both of its neighbours.

        >>> list(peaks([1, 3, 2, 4, 1, 5]))
        [1, 3]

    The first and last items have only one neighbour and are never peaks,
    so fewer than three items yield nothing. Plateaus are not peaks:

        >>> list(peaks([1, 2, 2, 1]))
        []

    This works lazily on any iterable: to decide whether the item at index
    *i* is a peak it reads only up to the item at index *i* + 1.

    """
    before = current = _marker
    for index, after in enumerate(iterable):
        if index >= 2 and before < current > after:
            yield index - 1
        before, current = current, after
