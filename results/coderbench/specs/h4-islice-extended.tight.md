Checked the stub, imports, and test setup (the doctests aren't picked up by plain pytest, so the check uses `--doctest-modules`). Here's the spec:

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` contains extra iterator tools built on top of `itertools`. `islice_extended` works like `itertools.islice`, but `start`, `stop` and `step` may also be negative, just like list slicing. It must keep only as many items in memory as it needs, so it still works on infinite iterators where possible. Right now the class and its helper `_islice_helper` only raise `NotImplementedError`. Your job is to implement both.

FILES: Change only `more_itertools/more.py`:
- `class islice_extended`, lines 2676-2703. Keep the docstring at lines 2677-2700 exactly as it is. Replace only the `__init__` at lines 2702-2703 and add the new methods.
- `def _islice_helper(it, s)`, lines 2706-2707.

READ ONLY: Use Read with `offset` and `limit`. Never read a whole file because these files are large.
- `more_itertools/more.py` lines 1-60 (imports; `deque`, `islice` and `_marker` are already imported).
- `more_itertools/more.py` lines 2676-2708 (the code you will change).
- `more_itertools/more.pyi` lines 588-594 (type stub that shows the public methods).
Do not read anything else.

SIGNATURE (keep exactly):
- `class islice_extended:` with `def __init__(self, iterable, *args):`, `def __iter__(self):`, `def __next__(self):` and `def __getitem__(self, key):`
- `def _islice_helper(it, s):` where `it` is an iterator and `s` is a `slice` object. It is a generator function, so it must use `yield`.

STEPS:
1. Write `islice_extended.__init__(self, iterable, *args)`:
   - Set `it = iter(iterable)`.
   - If `args` is not empty, set `self._iterator = _islice_helper(it, slice(*args))`. Otherwise set `self._iterator = it`.
2. `__iter__` returns `self`. `__next__` returns `next(self._iterator)`.
3. `__getitem__(self, key)`:
   - If `isinstance(key, slice)`, return `islice_extended(_islice_helper(self._iterator, key))`.
   - Otherwise raise `TypeError('islice_extended.__getitem__ argument must be a slice')`.
4. `_islice_helper(it, s)`, setup:
   - Read `start = s.start` and `stop = s.stop`.
   - If `s.step == 0`, raise `ValueError('step argument must be a non-zero integer or None.')`.
   - Set `step = s.step or 1`.
5. Positive step (`step > 0`): first, if `start` is None, set it to 0. Then there are three cases:
   - 5a. `start < 0`:
     - Build `cache = deque(enumerate(it, 1), maxlen=-start)`. This reads the whole input but keeps only the last `-start` items, as (1-based count, item) pairs.
     - `len_iter = cache[-1][0]` if `cache` is not empty, else 0.
     - `i = max(len_iter + start, 0)`.
     - Compute `j`: if `stop` is None, `j = len_iter`; if `stop >= 0`, `j = min(stop, len_iter)`; otherwise `j = max(len_iter + stop, 0)`.
     - `n = j - i`. If `n <= 0`, return.
     - For `index` in `range(n)`: if `index % step == 0`, `yield cache.popleft()[1]`. Otherwise just call `cache.popleft()` and discard the result.
     - Do not store the popped item in a variable. That would keep the item alive longer than needed.
   - 5b. `stop` is not None and `stop < 0` (and `start >= 0`):
     - Skip `start` items with `next(islice(it, start, start), None)`.
     - Fill `cache = deque(islice(it, -stop), maxlen=-stop)`.
     - For `index, item` in `enumerate(it)`:
       - If `index % step == 0`, `yield cache.popleft()`. Otherwise call `cache.popleft()` and discard the result.
       - Then call `cache.append(item)`.
   - 5c. Otherwise: `yield from islice(it, start, stop, step)`.
6. Negative step (`step < 0`): first, if `start` is None, set it to -1. Then there are two cases:
   - 6a. `stop` is not None and `stop < 0`:
     - `n = -stop - 1`.
     - `cache = deque(enumerate(it, 1), maxlen=n)`.
     - `len_iter = cache[-1][0]` if `cache` is not empty, else 0.
     - If `start < 0`: `i, j = start, stop`. Otherwise: `i, j = min(start - len_iter, -1), None`.
     - For each `(index, item)` in `list(cache)[i:j:step]`, yield `item`.
   - 6b. Otherwise (`stop` is None or `stop >= 0`):
     - If `stop` is not None, skip `stop + 1` items: set `m = stop + 1`, then call `next(islice(it, m, m), None)`.
     - Choose `i` and `n` with the first rule that matches:
       - If `start < 0`: `i = start`, `n = None`.
       - Else if `stop` is None: `i = None`, `n = start + 1`.
       - Otherwise: `i = None`, `n = start - stop`. If `n <= 0`, return.
     - `cache = list(islice(it, n))`.
     - `yield from cache[i::step]`.
7. Run the CHECK command.

EXAMPLES:
- `list(islice_extended(iter('abcdefgh'), -4, -1))` returns `['e', 'f', 'g']`
- `list(islice_extended(count(), 110, 99, -2))` returns `[110, 108, 106, 104, 102, 100]`. This uses the infinite `itertools.count`.
- `list(islice_extended(map(str, count()))[10:20:2])` returns `['10', '12', '14', '16', '18']`
- `list(islice_extended(range(10), 2, -2, 3))` returns `[2, 5]`. This must match `list(range(10))[2:-2:3]`.
- Edge case: `list(islice_extended([], -3, None, -1))` returns `[]`.
- Edge case: `list(islice_extended(range(5)))` returns `[0, 1, 2, 3, 4]`.
- Error case: `list(islice_extended([1, 2, 3], 0, 1, 0))` raises `ValueError`.
- Error case: `islice_extended(count())[3]` raises `TypeError`.
- General rule: for any list `L` and any start/stop/step (including None and negatives, but step not 0), `list(islice_extended(iter(L), start, stop, step)) == L[start:stop:step]`.

CONSTRAINTS:
- Change only the two places named in FILES. Keep the docstring byte-for-byte, because it is a doctest.
- Do not change imports and do not add dependencies. Use the `deque` and `islice` that are already imported.
- Do not edit `more_itertools/more.pyi`, `__all__`, or any test file.
- Never turn the whole input into a list except where the steps say to.
- `_islice_helper` must stay a generator. Because of that, a `ValueError` for step 0 appears when the result is iterated, which is expected.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k islice_extended`
Success means the last line reads `1 passed` (other tests may be deselected) and shows no failures or errors.

DONE WHEN:
- The CHECK passes.
- The class has `__init__`, `__iter__`, `__next__` and `__getitem__`, and behaves as in EXAMPLES.
- `_islice_helper` is implemented as in STEPS 4-6.
- No other part of the repository is changed.

REPORT: List the files you changed (only `more_itertools/more.py` is expected), the exact CHECK command you ran, and the last line of its output.