I've read the stub, its docstring, the imports and the existing tests. Here is the spec.

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator utilities. The class `seekable` wraps any iterable. It saves (caches) every item it pulls from the source, so the caller can move back to earlier positions or skip ahead with `seek` and `relative_seek`. Today the class has only a docstring and an `__init__` that raises `NotImplementedError`. Your job is to add the real methods so that every example in the docstring works.

FILES: `more_itertools/more.py`, class `seekable`, lines 2988-3100. The docstring is lines 2989-3097. Replace only the stub at lines 3099-3100 (`def __init__(self, *args, **kwargs): raise NotImplementedError`) with the methods listed below. Leave the docstring exactly as it is.

READ ONLY:
- `more_itertools/more.py` lines 2943-3101 (`SequenceView`, which you will use, then the `seekable` docstring and stub). Use Read with offset=2943 and limit=160.
- Do not read anything else. `more.py` is over 5,000 lines, so never read the whole file. Always use Read with offset and limit. Do not open the test files.

SIGNATURE: Replace the stub `__init__(self, *args, **kwargs)` with the methods below, in this order and with exactly these signatures:
- `def __init__(self, iterable, maxlen=None):`
- `def __iter__(self):`
- `def __next__(self):`
- `def __bool__(self):`
- `def peek(self, default=_marker):`
- `def elements(self):`
- `def __getitem__(self, index):`
- `def seek(self, index):`
- `def relative_seek(self, count):`

STEPS:
1. `__init__`: Set `self._source = iter(iterable)`. If `maxlen` is None, set `self._cache` to an empty list. Otherwise set `self._cache = deque([], maxlen)`. Set `self._index = None`. `None` means "not replaying from the cache; new items come from the source". An integer means "the next item comes from `self._cache[self._index]`".
2. `__iter__`: return `self`.
3. `__next__`:
   a. If `self._index` is not None, try to read `item = self._cache[self._index]`.
      - If that raises `IndexError`, set `self._index = None` and go on to step b.
      - Otherwise add 1 to `self._index` and return `item`.
   b. Call `item = next(self._source)`. Let any `StopIteration` propagate; do not catch it. Append `item` to `self._cache` and return `item`.
4. `peek(default=_marker)`:
   a. Try `peeked = next(self)`. If that raises `StopIteration`, re-raise it when `default is _marker`; otherwise return `default`.
   b. If `self._index` is None, set `self._index = len(self._cache)`.
   c. Subtract 1 from `self._index`. This moves the position back by one, so the next call to `next()` returns the same item again.
   d. Return `peeked`.
5. `__bool__`: call `self.peek()`. If it raises `StopIteration`, return False. Otherwise return True.
6. `elements`: return `SequenceView(self._cache)`. `SequenceView` is defined just above this class in the same file. A `deque` counts as a Sequence, so both cache types work.
7. `__getitem__(index)`: return `self._cache[index]`. This never advances the iterator. If the index is outside the cache, the `IndexError` propagates.
8. `seek(index)`:
   a. Set `self._index = index`.
   b. Compute `remainder = index - len(self._cache)`.
   c. If `remainder > 0`, call `consume(self, remainder)`. This pulls that many items forward. It stops quietly if the source runs out, so seeking past the end is not an error.
9. `relative_seek(count)`:
   a. If `self._index` is None, set it to `len(self._cache)`.
   b. Call `self.seek(max(self._index + count, 0))`. The `max` clamps negative targets to 0.

EXAMPLES:
- `it = seekable(str(n) for n in range(20)); next(it); next(it); next(it); it.relative_seek(2); next(it)` returns `'5'`. A following `it.relative_seek(-3); next(it)` returns `'3'`.
- `it = seekable('1234'); it.peek()` returns `'1'`. Then `list(it)` returns `['1','2','3','4']`, and `it.peek(default='empty')` returns `'empty'`.
- Edge case (maxlen): `it = seekable((str(n) for n in count()), maxlen=2)`. Call `next` 4 times, which gives `'0','1','2','3'`. Then `list(it.elements())` returns `['2','3']`. After `it.seek(0)`, four calls to `next` give `'2','3','4','5'`.
- Edge case (seek past the end): `it = seekable(range(20)); it.seek(20); list(it)` returns `[]`. After `it.seek(0)`, `next(it)` returns `0`.
- Error cases: `seekable([]).peek()` raises `StopIteration`. `next(seekable([]))` raises `StopIteration`. `seekable('ab')[0]` raises `IndexError`, because nothing has been cached yet. `bool(seekable([]))` returns `False`.

CONSTRAINTS:
- Change only the body of class `seekable` (the stub at lines 3099-3100). Do not edit the docstring, any other class or function, or the import lines.
- These names are already imported or defined in `more.py`; use them and add no imports:
  - `deque` (from collections)
  - `_marker` (sentinel meaning "no default given")
  - `consume(iterator, n)` (advances an iterator by n steps)
  - `SequenceView` (the class just above)
- No new dependencies. Do not create new files.

CHECK: `python -m pytest tests/test_more.py more_itertools/more.py --doctest-modules -q -k "seekable or wrap_class"`
It succeeds when the last line reads `N passed, M deselected` with N ≥ 2 and no `failed` or `error`. The doctest item `more_itertools.more.seekable` must be among the passed items. If a doctest fails, compare the expected and actual values it prints with the STEPS above, fix the code, and run the check again.

DONE WHEN:
- All docstring examples for `seekable` pass, which the check command confirms.
- `test_wrap_class` passes.
- `peek()` with no default on an exhausted iterator raises `StopIteration`, and with a default it returns the default.
- `relative_seek` never seeks below 0.
- Seeking past the end does not raise.
- With `maxlen`, the cache holds at most `maxlen` items.
- Nothing outside class `seekable` changed.

REPORT: List the files you changed (it should be only `more_itertools/more.py`), the exact check command you ran, and the last line of its output.