# Reference implementation for bank task f02 (run_spans). Appended to more_itertools/more.py only
# during bank validation; uses names more.py already imports (groupby).


def run_spans(iterable, key=None):
    """Yield ``(k, start, stop)`` for each maximal run of consecutive items
    of *iterable* that have equal keys.

    *k* is the run's key (the run's first item when *key* is ``None``),
    *start* is the index of the run's first item and *stop* is one past the
    index of its last item, so ``stop - start`` is the length of the run.

        >>> list(run_spans('aaabcc'))
        [('a', 0, 3), ('b', 3, 4), ('c', 4, 6)]
        >>> list(run_spans('aAbB', key=str.lower))
        [('a', 0, 2), ('b', 2, 4)]

    An empty iterable yields nothing.

    """
    start = 0
    for k, group in groupby(iterable, key):
        stop = start + sum(1 for _ in group)
        yield k, start, stop
        start = stop
