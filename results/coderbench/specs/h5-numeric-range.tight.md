ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator helpers. `numeric_range` is a range-like `Sequence` that accepts any orderable numeric type for start, stop and step: int, float, `Decimal`, `Fraction`, and also `datetime` start/stop with a `timedelta` step. Right now the class has only its docstring and an `__init__` that raises `NotImplementedError`. In this slice you write the whole class body so that it behaves like the built-in `range`.

FILES: Change only `more_itertools/more.py`, class `numeric_range`, lines 2266-2320. Keep the docstring (lines 2267-2317) exactly as it is. Replace the `__init__` at lines 2319-2320 and add the methods described in STEPS directly below it, inside the class. The next function, `def count_cycle`, starts at line 2323 and must not be touched.

READ ONLY (use the Read tool with offset and limit, and never read a whole file; these files are thousands of lines long):
- `more_itertools/more.py` lines 1-60 (the imports). Use offset=1, limit=60.
- `more_itertools/more.py` lines 2266-2322 (the class to implement). Use offset=2266, limit=57.
- `more_itertools/more.pyi` lines 535-570 (the type stub, which lists every method the class needs). Use offset=535, limit=36.
Read nothing else.

SIGNATURE: `class numeric_range(Sequence):` stays unchanged, and so does `def __init__(self, *args, **kwargs):`.

STEPS:
1. Add a class attribute `_EMPTY_HASH = hash(range(0, 0))`.
2. `__init__(self, *args, **kwargs)`:
   a. If `kwargs` is not empty, raise `TypeError('numeric_range() takes no keyword arguments')`.
   b. Let `argc = len(args)`.
      - If `argc == 1`: `self._stop = args[0]`, `self._start = type(self._stop)(0)`, and `self._step = type(self._stop - self._start)(1)`.
      - If `argc == 2`: unpack `self._start, self._stop = args` and set `self._step = type(self._stop - self._start)(1)`.
      - If `argc == 3`: unpack start, stop and step from `args`.
      - If `argc == 0`: raise `TypeError(f'numeric_range expected at least 1 argument, got {argc}')`.
      - If `argc > 3`: raise `TypeError(f'numeric_range expected at most 3 arguments, got {argc}')`.
   c. Set `self._zero = type(self._step)(0)`. This works for `timedelta` too.
   d. If `self._step == self._zero`, raise `ValueError('numeric_range() arg 3 must not be zero')`.
   e. Set `self._growing = self._step > self._zero`.
3. Add `_len` as a `@cached_property` (`cached_property` is already imported).
   - If growing, use `start, stop, step = self._start, self._stop, self._step`. Otherwise swap the ends and negate the step: `start, stop, step = self._stop, self._start, -self._step`.
   - Set `distance = stop - start`. If `distance <= self._zero`, return 0.
   - Otherwise compute `q, r = divmod(distance, step)` and return `int(q) + int(r != self._zero)`.
4. `__len__` returns `self._len`.
5. `__bool__`: if growing, return `self._start < self._stop`; otherwise return `self._start > self._stop`.
6. `_get_by_index(self, i)` (i is an int):
   - If `i < 0`, add `self._len` to it.
   - If `i` is still below 0, or `i >= self._len`, raise `IndexError('numeric range object index out of range')`.
   - Return `self._start + i * self._step`.
7. `__iter__`:
   - Build a generator of `self._start + n * self._step` for `n` in `count()` (already imported from itertools).
   - If growing, return `takewhile(partial(gt, self._stop), values)`. Otherwise return `takewhile(partial(lt, self._stop), values)`. `takewhile`, `partial`, `gt` and `lt` are all already imported.
8. `__getitem__(self, key)`:
   - If `key` is a `slice`:
     - Compute `r = range(self._len)[key]`. This lets the built-in range normalise all slice indices, including negative and out-of-range ones and negative slice steps.
     - Return `numeric_range(self._start + r.start * self._step, self._start + r.stop * self._step, self._step * r.step)`.
   - Otherwise:
     - Try `i = operator.index(key)`. Import with a local `from operator import index as _index` inside the method, or add `index` to the existing `from operator import (...)` list at lines 32-41. This accepts ints, bools and numpy ints.
     - If that raises `TypeError`, raise `TypeError(f'numeric range indices must be integers or slices, not {type(key).__name__}')`.
     - Return `self._get_by_index(i)`.
9. `__contains__(self, elem)`:
   - Wrap the whole body in `try` / `except TypeError: return False`, so that objects of an incompatible type are simply not contained.
   - If growing: if `self._start <= elem < self._stop`, return `(elem - self._start) % self._step == self._zero`.
   - If not growing: if `self._start >= elem > self._stop`, return `(self._start - elem) % (-self._step) == self._zero`.
   - In every other case return False.
10. `index(self, value, start=0, stop=None)`:
    - Compute the position `pos` like this:
      - Growing: if `self._start <= value < self._stop`, compute `q, r = divmod(value - self._start, self._step)`. If `r == self._zero`, set `pos = int(q)`.
      - Not growing: same as above, but use `self._start >= value > self._stop` and `divmod(self._start - value, -self._step)`.
      - Wrap these comparisons in `try` / `except TypeError` and treat a `TypeError` as "not found".
    - If `pos` was found and `pos in range(self._len)[start:stop]`, return `pos`.
    - Otherwise raise `ValueError(f'{value} is not in numeric range')`.
11. `count(self, value)` returns `int(value in self)`.
12. `__eq__(self, other)`:
    - If `other` is not a `numeric_range`, return False.
    - If either range is empty (`not self` / `not other`), return True only when both are empty.
    - Otherwise return `self._start == other._start and self._step == other._step and self._get_by_index(-1) == other._get_by_index(-1)`.
13. `__hash__`: if `self` is non-empty, return `hash((self._start, self._get_by_index(-1), self._step))`. Otherwise return `self._EMPTY_HASH`.
14. `__reversed__`: return `iter(numeric_range(self._get_by_index(-1), self._start - self._step, -self._step))`. If the range is empty, return `iter(())` first, because `_get_by_index` would raise on an empty range.
15. `__repr__`:
    - If `self._step == 1`, return `f'numeric_range({self._start!r}, {self._stop!r})'`.
    - Otherwise return `f'numeric_range({self._start!r}, {self._stop!r}, {self._step!r})'`.
16. `__reduce__` returns `(numeric_range, (self._start, self._stop, self._step))`.
17. Run the CHECK command.

EXAMPLES:
- `list(numeric_range(3.5))` -> `[0.0, 1.0, 2.0, 3.0]`, and `len(numeric_range(3.5))` -> `4`
- `numeric_range(1.0, 9.0, 1.5)[1:]` == `numeric_range(2.5, 9.0, 1.5)` -> `True`, and `numeric_range(0, 10)[::-1]` iterates as `9, 8, ..., 0`
- `list(numeric_range(3, -1, -1.0))` -> `[3.0, 2.0, 1.0, 0.0]`, and `list(reversed(numeric_range(0, 3)))` -> `[2, 1, 0]`
- Edge case: `numeric_range(5, 1) == numeric_range(10, 0)` -> `True` (both are empty). Also `bool(numeric_range(5, 1))` -> `False` and `hash(numeric_range(5, 1)) == hash(range(0, 0))`.
- Error cases:
  - `numeric_range(1, 5, 0)` -> `ValueError`
  - `numeric_range(0, 3)[3]` -> `IndexError`
  - `numeric_range(0, 3)[1.0]` -> `TypeError`
  - `numeric_range(0, 3).index(7)` -> `ValueError`
  - `numeric_range()` -> `TypeError`

CONSTRAINTS:
- Do not change the class docstring, the class line, the `__init__` signature, `__all__`, or any other function in the file.
- Do not edit `more_itertools/more.pyi` or anything under `tests/`.
- Add no new dependencies and no new module-level imports, except optionally adding `index` to the existing `from operator import (...)` block.
- These names are already imported at the top of `more.py` and you may use them: `Sequence`, `cached_property`, `partial`, `count`, `takewhile`, `gt`, `lt`.
- The class must work with int, float, `Decimal`, `Fraction`, and `datetime` start/stop with a `timedelta` step. Use only arithmetic, comparison, `divmod` and `%`, all of which these types support. Never call `float()` or `math` functions on the values.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k numeric_range`
Success means the last line reads `1 passed` (plus a count of deselected tests) and shows no failures or errors.

DONE WHEN:
- The CHECK passes.
- `__init__` no longer raises `NotImplementedError`.
- Every method in STEPS 1-16 exists inside `numeric_range`.
- The EXAMPLES above would hold.
- No other code in the file has changed.

REPORT: List the files you changed (it should be `more_itertools/more.py` only), the exact CHECK command you ran, and the last line of its output.