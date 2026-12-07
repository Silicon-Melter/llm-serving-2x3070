I've read the stubs and their callers. Writing the spec now.

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main library of iterator helpers. `islice_extended` extends `itertools.islice`. It accepts negative `start`, `stop` and `step` (and `None` for any of them), and it also supports slice syntax (`islice_extended(it)[a:b:c]`). It must stay lazy: it holds only as many items in memory as the slice needs, so it works on infinite iterators wherever that is possible. Right now both `islice_extended` (around line 2676) and its generator helper `_islice_helper(it, s)` (around line 2706) only raise `NotImplementedError`. This slice fills them in.

FILES: `more_itertools/more.py` (only the `islice_extended` class body and the `_islice_helper` function).

CHANGE:
1. `islice_extended` class (keep the docstring exactly as it is). The type stub `more_itertools/more.pyi:588` already fixes the interface:
   - `__init__(self, iterable, *args)`: call `iter(iterable)`. If `args` is non-empty, the internal iterator is `_islice_helper(it, slice(*args))`. That means `islice_extended(it, stop)`, `(it, start, stop)` and `(it, start, stop, step)` behave like the `islice`/`slice` argument forms. With no `args`, the internal iterator is the plain iterator.
   - `__iter__` returns `self`. `__next__` returns the next item of the internal iterator.
   - `__getitem__(self, key)`: if `key` is a `slice`, return a new `islice_extended` that wraps `_islice_helper(<internal iterator>, key)`. Otherwise raise `TypeError('islice_extended.__getitem__ argument must be a slice')`.
2. `_islice_helper(it, s)` is a generator. Its output must equal `list(source)[s.start:s.stop:s.step]` for every combination of int/None values. Rules:
   - If `s.step == 0`, raise `ValueError('step argument must be a non-zero integer or None.')`. Because this is a generator, the error appears on first iteration. Treat `step=None` as 1.
   - Never pass a negative value to `itertools.islice`, because it raises `ValueError` on negatives. Translate negatives yourself.
   - Positive step, `start` is None or >= 0:
     - If `stop` is None or >= 0, delegate to `islice(it, start, stop, step)`.
     - If `stop < 0`, skip `start` items, then keep a sliding `collections.deque` window of `-stop` items. Each new item read lets you release the oldest cached item, and you yield the released items that land on the step grid. This keeps memory at O(|stop|).
   - Positive step, `start < 0`: read the whole iterable into a `deque(maxlen=-start)` and track how many items were consumed (e.g. via `enumerate`), so the total length is known. Use that length to turn `stop` into an absolute index, clamping like list slicing. Then yield the right portion of the cache with `islice` over the deque. Return nothing if the range is empty.
   - Negative step, `start` is None or negative: the end of the iterable is required. Cache only as much of the tail as needed. With a negative `start`, use `deque(maxlen=-start)`; with `None`, the whole remainder must be cached. Then work out the absolute positions of `start` and `stop` from the counted length and yield in reverse with the step stride.
   - Negative step, `start >= 0`: read at most `start + 1` items with `islice` (this must work on infinite iterators; see the `count()` doctest). Then work out the stop bound and yield the cached items in reverse with the stride.
     - If `stop` is None or >= 0, the bound is clear from the cached items alone.
     - If `stop < 0`, you have to know the total length, so consume the rest of the iterator while counting. You may discard those extra items rather than keep them.
   - Clamp out-of-range indexes the same way list slicing does: an empty source, or `start`/`stop` past either end, gives an empty or truncated result and never an error.
   - Use helpers that `more.py` already imports (`deque`, `islice`, `consume`, `take`, etc.).

CONSTRAINTS: Do not change the docstring, the `__all__` entry, `more.pyi`, or any other function. Add no new imports from outside the standard library. Add no new dependencies. Follow the existing code style (PEP 8, 79-column lines, no type hints in `more.py`). Do not add test files to the repo. The current tests do not cover this function, so do your checks in throwaway pytest tests that you delete before reporting, or describe them in your report.

TESTS:
- `python -m pytest tests/test_more.py -q` (no regressions).
- `python -m pytest --doctest-modules more_itertools/more.py -q` (the three `islice_extended` docstring examples must pass).
- New behaviour to check (in a temporary pytest file you delete afterwards):
  - Exhaustive comparison: for source lengths 0..10, and for every `start`/`stop` in `[None] + list(range(-12, 13))` and every `step` in `[None] + [s for s in range(-4, 5) if s != 0]`:
    - `list(islice_extended(iter(range(n)), start, stop, step))` equals `list(range(n))[start:stop:step]`.
    - `list(islice_extended(iter(range(n)))[start:stop:step])` gives the same result.
  - `islice_extended(count(), 110, 99, -2)` gives `[110, 108, 106, 104, 102, 100]`.
  - `islice_extended(count())[10:20:2]` works.
  - `islice_extended(count(), 5)` gives `0..4`.
  - Laziness: with an iterator that counts how many items it yields, `islice_extended(it, 3, 7)` reads no more than 7 items. Negative step with a non-negative start and a non-negative stop reads at most `start + 1` items.
  - Step 0 raises `ValueError` when iterated.
  - `islice_extended(x)[3]` raises `TypeError`.
  - The result is its own iterator (`iter(obj) is obj`).

DONE WHEN: Both stubs are implemented. Every check in TESTS passes. `tests/test_more.py` has no new failures. No other code is changed.

REPORT: List the files you changed with a short summary of the approach for each case of `_islice_helper`. Include every pytest command you ran, with its full final summary output (pass/fail counts). Say what temporary checks you wrote and confirm you deleted them. Note any case where behaviour differs from list slicing, or any part of the spec you could not meet.