ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds iterator utilities. Most are functions, and a few are wrapper classes such as `peekable` and `SequenceView`. The class `seekable` (around line 2988) has only its docstring and an `__init__` that raises `NotImplementedError`. This slice implements it. The behaviour must match its docstring and the public signature in `more_itertools/more.pyi` (around line 635). `make_decorator` tests in `tests/test_more.py` already depend on it.

FILES: `more_itertools/more.py` (only the body of `class seekable`)

CHANGE:
Replace the stub `__init__` with a full implementation. Keep the docstring exactly as it is. Use this state model:
- `self._source = iter(iterable)`
- `self._cache`: a plain `list` when `maxlen is None`, otherwise `collections.deque([], maxlen)`. `deque` is already imported.
- `self._index`: `None` means "reading live from the source". An int means "replaying from the cache at this position".

Methods (signatures follow `more.pyi`):
1. `__init__(self, iterable, maxlen=None)`: set up the state above. Iterate lazily: do not consume the source here.
2. `__iter__`: return `self`.
3. `__next__`:
   - If `_index` is not `None`, try to return `self._cache[self._index]` and add 1 to `_index`.
   - If that lookup raises `IndexError`, set `_index = None` and fall through.
   - Otherwise (live mode), take `next(self._source)`, append it to the cache, and return it.
   - Let the source's `StopIteration` propagate. Exhaustion must not be permanent: a later `seek(0)` must replay the cache.
4. `peek(self, default=_marker)`:
   - Get the next item by calling `next(self)`.
   - If that raises `StopIteration`: re-raise it when no default was given, otherwise return `default`.
   - On success, step the position back one place so the item is returned again. If `_index` is `None`, first set it to `len(self._cache)`; then subtract 1 from `_index`.
   - `_marker` is already imported from `.recipes`.
5. `__bool__`: return `True` if `peek()` succeeds and `False` if it raises `StopIteration`. It must not advance the iterator.
6. `elements()`: return `SequenceView(self._cache)`. This must be a live view of the cache itself, not a copy, so it updates as iteration continues. For the unbounded case the repr must be `SequenceView(['0', '1', '2'])`, which works because the cache is a list.
7. `seek(self, index)`:
   - Set `_index = index`.
   - If `index` is greater than `len(self._cache)`, advance by the difference using `consume(self, remainder)`. `consume` is already imported.
   - Seeking past the end of the source must not raise; `list(it)` should then be `[]`.
   - Indexes are positions in the cache. With `maxlen`, index 0 is the oldest item still cached (docstring: after `maxlen=2` and four `next` calls, `seek(0)` yields `'2'`).
8. `relative_seek(self, count)`:
   - If `_index` is `None`, set it to `len(self._cache)`. This is the current position.
   - Then call `self.seek(max(self._index + count, 0))`, so seeking backward past the start lands at 0.
9. `__getitem__(self, index)`: return `self._cache[index]`. Negative indexes work like normal list indexing.

CONSTRAINTS:
- Change nothing outside `class seekable`.
- Keep the docstring exactly as it is, since its examples are run as doctests.
- Use only names already imported in `more.py` (`deque`, `consume`, `_marker`, `SequenceView`). Add no new imports or dependencies.
- Do not edit `more.pyi`, `__all__`, or the tests.
- Follow the existing code style (4-space indentation, no type hints in `.py`).

TESTS:
- `python -m pytest --doctest-modules more_itertools/more.py -q`: all doctests must pass, including every `seekable` example.
- `python -m pytest tests/test_more.py -q`: must pass, including `MakeDecoratorTests.test_wrap_class`.
- Also check these behaviours. You may add a temporary scratch test file, but delete it before reporting.
  - `list(seekable([1,2,3,4,5]))` returns `[1,2,3,4,5]`.
  - `seekable([]).peek(7)` returns `7`.
  - `seekable([]).peek()` raises `StopIteration`.
  - `bool(seekable([]))` is `False` and `bool(seekable(range(3)))` is `True`. Calling `bool` does not consume anything.
  - On `seekable(range(10))`: `next` gives 0, then `peek()` gives 1 twice, then `next` gives 1.
  - Calling `peek()` while replaying after `seek(0)` returns the cached item and does not advance.
  - `relative_seek(-100)` goes to position 0.
  - After exhausting the iterator, `seek(0)` replays from the start.
  - With `maxlen=3`, the cache never holds more than 3 items.
  - Calling `next()` after exhaustion keeps raising `StopIteration`.

DONE WHEN:
- `seekable` is fully implemented as described.
- Both pytest commands above pass with no failures.
- No files other than `more_itertools/more.py` are modified and no scratch files remain.

REPORT:
- The files you changed.
- The new `seekable` class body.
- The exact pytest commands you ran, with the final summary line of each.
- Any behaviour that did not match this spec or the docstring.