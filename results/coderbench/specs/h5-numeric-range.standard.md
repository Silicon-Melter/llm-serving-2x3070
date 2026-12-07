ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main library of iterator tools. `numeric_range` is an extension of the built-in `range()` that accepts any orderable numeric-like type: int, float, `Decimal`, `Fraction`, and `datetime` with a `timedelta` step. Right now the class only has its docstring and an `__init__` that raises `NotImplementedError`. This slice implements it so it acts like `range` as a full sequence type. The typed interface it must match is already declared in `more_itertools/more.pyi` (around line 535).

FILES:
- `more_itertools/more.py`: the `numeric_range` class body, around line 2266. Change nothing else in this file.
- `tests/test_more.py`: add a new `NumericRangeTests(TestCase)` class. `Decimal`, `Fraction`, `datetime`, `timedelta`, `pickle`'s `dumps`/`loads`, `Sequence` and `Hashable` are already imported there.

CHANGE:
Implement `numeric_range(Sequence)` with these methods: `__init__(*args)`, `__bool__`, `__contains__`, `__eq__`, `__hash__`, `__getitem__`, `__iter__`, `__len__`, `__reduce__`, `__repr__`, `__reversed__`, `count`, `index`. Keep the existing docstring exactly as it is. All its examples must pass as doctests.

1. Constructor. Arguments are positional only; accept `*args`.
   - With 0 arguments, raise `TypeError` ("numeric_range expected at least 1 argument, got 0"). With more than 3, raise `TypeError` ("numeric_range expected at most 3 arguments, got N").
   - 1 argument (stop): `start = type(stop)(0)` and `step = type(stop - start)(1)`.
   - 2 arguments (start, stop): `step = type(stop - start)(1)`. For datetimes this gives `timedelta(1)`, which is one day.
   - 3 arguments: use them as given.
   - Store `start`, `stop` and `step`, plus a zero value `type(step)(0)` and a flag saying whether the range grows (`step > zero`). If `step == zero`, raise `ValueError`.
   - Don't convert or coerce the values. Item types come from `start + n * step`, so `numeric_range(3, -1, -1.0)` yields floats.
2. `__len__`: for a growing range, distance = `stop - start`. For a shrinking range, use `start - stop` and `-step`. If distance <= zero, the length is 0. Otherwise compute `q, r = divmod(distance, step)` and the length is `int(q) + (r != zero)`. This works for float, Decimal, Fraction and timedelta. Always return a plain `int`.
3. `__bool__`: return `len(self) > 0`, or the equivalent comparison of start and stop.
4. `__getitem__`:
   - Integer key: accept anything that supports `operator.index`. Negative indexes count from the end. An out-of-range index raises `IndexError` ("numeric range object index out of range"). The result is `start + i * step`.
   - Slice key: return a new `numeric_range`. Recommended approach: let `r = range(len(self))[key]`, which handles negative, None, out-of-bounds and negative-step slices exactly like `range`. Then build `numeric_range(start + r.start*step, start + r.stop*step, step * r.step)`.
   - Slicing with a zero slice step raises `ValueError`, and non-integer slice parts raise `TypeError`, the same way `range` does.
   - Any other key type raises `TypeError`.
5. `__iter__` and `__reversed__`: these must agree exactly with `len` and indexing. Yield `start + i * step` for `i` in `range(len(self))`, going forwards or in reverse. Both must be lazy; don't build a list.
6. `__contains__`: true only if the value lies within the range bounds, using the right direction for the step, and `(value - start) % step == zero`. For a shrinking range, use `(start - value) % (-step)`. A value that can't be compared or subtracted (for example `'a' in numeric_range(3)`) returns `False`; it must not raise.
7. `index(value)`: use the same bounds check and divmod as above and return `int(q)` when the remainder is zero. Otherwise raise `ValueError` (f"{value!r} is not in numeric range"), and also raise `ValueError` for values that can't be compared. `count(value)` returns `int(value in self)`.
8. `__eq__`: follow `range` semantics.
   - When `other` is not a `numeric_range`, return `NotImplemented`, so the result ends up `False`.
   - Two ranges are equal if they have the same length and, when non-empty, the same first element and, when the length is greater than 1, the same step. So all empty ranges are equal, and `numeric_range(0, 1, 1) == numeric_range(0, 1, 5)`.
9. `__hash__`: must be consistent with `__eq__`. All empty ranges get one constant hash. Otherwise hash a tuple of (length, start, step), where step is replaced by `None` when the length is 1.
10. `__repr__`: if `step == 1`, return `numeric_range(<start!r>, <stop!r>)`; otherwise `numeric_range(<start!r>, <stop!r>, <step!r>)`. The comparison is false for a timedelta step, so it gets the 3-argument form.
11. `__reduce__`: return `(numeric_range, (start, stop, step))` so the object round-trips through pickle.

CONSTRAINTS:
- Standard library only, and no new imports at module level unless they're needed. `operator.index` or `math`-style helpers are fine. Match the existing code style (4-space indent, f-strings).
- Don't touch any other function, `__all__`, `more.pyi` or the docs.
- Large ranges must stay O(1) for len, indexing, containment and index. Never iterate the range to answer those.

TESTS:
- Doctests: `python -m pytest --doctest-modules more_itertools/more.py -q`
- Unit tests: `python -m pytest tests/test_more.py -q`
- Put new tests in `NumericRangeTests` in `tests/test_more.py`. Cover at least:
  - The constructor with 1, 2 and 3 arguments for int, float, Decimal, Fraction and datetime/timedelta.
  - `TypeError` for 0 or 4 arguments, and `ValueError` for a zero step.
  - Empty ranges: `numeric_range(5, 1)`, `numeric_range(1, 5, -1)`, `numeric_range(0)`. Their `len` is 0, `bool` is False and `list` is `[]`.
  - Negative steps: `numeric_range(3, -1, -1.0)`, and `len` of the float range `numeric_range(0, 1, 0.3)` (which is 4).
  - Indexing, including negative indexes and `IndexError`.
  - Slicing, compared against `range` over many start/stop/step combinations, including negative slice steps and out-of-bounds bounds. `list(numeric_range(a, b, c)[s]) == list(range(a, b, c)[s])`.
  - `in` and `count` and `index`, including off-step values, out-of-range values, values that can't be compared, and `ValueError` from `index`.
  - Equality and hash: empty ranges are equal, single-element ranges with different steps are equal, and a `numeric_range` doesn't equal a `range` or a list.
  - `reversed` gives `list(reversed(...)) == list(...)[::-1]`.
  - `repr` for a step of 1, other steps, and Decimal.
  - Pickle round-trip.
  - `isinstance(numeric_range(3), (Sequence, Hashable))`.

DONE WHEN:
- Both test commands above pass, all docstring examples in `numeric_range` pass, and the new `NumericRangeTests` pass.
- Nothing outside the `numeric_range` class body and the new test class was changed.
- If a failure exists that has nothing to do with `numeric_range`, don't fix it. Report it.

REPORT:
- The list of files you changed.
- Both exact test commands and their final summary output: pass/fail counts, plus the full text of any failures.
- A short note on any behaviour where you departed from this spec or where the spec was unclear, and what you chose.