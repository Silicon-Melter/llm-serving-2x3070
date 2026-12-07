# Reference implementation for bank task f01 (drop_last). Appended to more_itertools/more.py only
# during bank validation; uses names more.py already imports (deque).


def drop_last(iterable, n=1):
    """Yield the items of *iterable* except the last *n*.

        >>> list(drop_last('ABCDE', 2))
        ['A', 'B', 'C']
        >>> list(drop_last([1, 2, 3]))
        [1, 2]

    If *iterable* has *n* or fewer items, nothing is yielded. ``n=0`` yields
    every item. A negative *n* raises ``ValueError``.

    This works lazily on any iterable, including infinite iterators, and
    holds at most *n* + 1 items in memory at a time.

    """
    if n < 0:
        raise ValueError('n must be at least 0')

    def generator():
        buffer = deque()
        for item in iterable:
            buffer.append(item)
            if len(buffer) > n:
                yield buffer.popleft()

    return generator()
