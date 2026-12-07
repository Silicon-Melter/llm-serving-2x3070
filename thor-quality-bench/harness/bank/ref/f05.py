# Reference implementation for bank task f05 (nth_occurrence). Appended to more_itertools/more.py
# only during bank validation; uses names more.py already imports (_marker).


def nth_occurrence(iterable, value, n=1, default=_marker):
    """Return the index of the *n*-th occurrence (counting from 1) of
    *value* in *iterable*. An item is an occurrence when ``item == value``.

        >>> nth_occurrence('abcabc', 'b')
        1
        >>> nth_occurrence('abcabc', 'b', 2)
        4

    If there are fewer than *n* occurrences, return *default* if it was
    given, otherwise raise ``ValueError``:

        >>> nth_occurrence('abc', 'b', 2, default=None) is None
        True

    *n* must be at least 1, otherwise ``ValueError`` is raised (even if
    *default* is given). The iterable is consumed only up to and including
    the *n*-th occurrence.

    """
    if n < 1:
        raise ValueError('n must be at least 1')
    remaining = n
    for index, item in enumerate(iterable):
        if item == value:
            remaining -= 1
            if remaining == 0:
                return index
    if default is _marker:
        raise ValueError(f'fewer than {n} occurrences of {value!r}')
    return default
