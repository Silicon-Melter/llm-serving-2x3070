ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.minmax` returns `(smallest, largest)` from one pass over an iterable. It looks at items two at a time to save comparisons. There are two typo bugs in the comparison loop, one in the `key=None` branch and one in the `key=` branch, so the function sometimes returns a wrong minimum or a wrong maximum. This slice fixes both bugs and adds a small test class.

FILES:
- `more_itertools/more.py`, function `minmax`, lines 4859-4941 today. Change only lines 4911-4939 (the loop body). Do not change the docstring.
- `tests/test_more.py`: add one new test class at the very end of the file, after line 7378.

READ ONLY (use Read with `offset` and `limit`; never read a whole file, because both files are over 6,000 lines):
- `more_itertools/more.py` offset 4894, limit 48 (lines 4894-4941, the function body).
- `tests/test_more.py` offset 7366, limit 14 (lines 7366-7379, the end of the file, to see the style and where to append).
Read nothing else. `mi` (the `more_itertools` module) and `TestCase` are already imported at the top of `tests/test_more.py`.

SIGNATURE (unchanged):
`def minmax(iterable_or_value, *others, key=None, default=_marker):`

STEPS:
1. Read `more_itertools/more.py` lines 4894-4941.
2. Bug 1 is in the `key is None` branch, in the `else:` block near line 4919. It currently reads `if x < hi:` and then `lo = x`. The test must compare `x` with the current minimum, so change `if x < hi:` to `if x < lo:`. Leave the next line (`lo = x`) as it is.
3. Bug 2 is in the `else:` (key) branch, near line 4934. It currently reads `hi, hi_key = x, y_key`. The new maximum is `x`, so its key must be `x_key`. Change that line to `hi, hi_key = x, x_key`.
4. Check the other assignments in both branches. Every update must pair an item with that same item's key: `lo` gets the smaller item and `hi` gets the larger one. Each `lo` test compares with `lo`/`lo_key`, and each `hi` test compares with `hi`/`hi_key`. Lines 4913-4917, 4921-4922 and 4930-4932, 4936-4939 are already correct. Do not touch them.
5. Do not change anything else in the function: the empty-input handling, `default`, `zip_longest(it, it, fillvalue=lo)`, and the docstring all stay as they are.
6. At the end of `tests/test_more.py`, leave two blank lines and then add `class MinMaxTests(TestCase):` with one test method for each example in EXAMPLES below. Call the function as `mi.minmax(...)` and use `self.assertEqual`. For the error case, use `with self.assertRaises(ValueError):`.
7. Run the CHECK command.

EXAMPLES:
- `minmax([5, 2, 3, 3, 4])` -> `(2, 5)`. This is the reported bug; today it returns `(3, 5)`.
- `minmax([1, 5, 3, 4], key=lambda v: v)` -> `(1, 5)`. This is the key bug; today it returns `(1, 4)`.
- `minmax(4, 2, 6)` -> `(2, 6)`, and `minmax([5, 30], key=str)` -> `(30, 5)`.
- Edge cases: `minmax([7])` -> `(7, 7)`, and `minmax([], default=(0, 0))` -> `(0, 0)`.
- Error case: `minmax([])` raises `ValueError`.

CONSTRAINTS:
- Keep the pairwise algorithm and the two separate branches (`key is None` and with key). Do not replace them with the built-in `min()`/`max()` and do not sort.
- Do not change the signature, the docstring, the error message, or any other function.
- `zip_longest` and `_marker` are already imported or defined in `more.py`. Add no imports and no new dependencies.
- In `tests/test_more.py`, only append the new class. Do not edit existing tests.
- The only shell command you may run is `python -m pytest ...`.

CHECK: `python -m pytest tests/test_more.py -q -k MinMaxTests`
Success means the last line says `N passed` (N is the number of test methods you added), with no `failed` or `error`.

DONE WHEN:
- `more_itertools/more.py` has exactly two changed lines: `if x < hi:` becomes `if x < lo:`, and `hi, hi_key = x, y_key` becomes `hi, hi_key = x, x_key`.
- `MinMaxTests` is at the end of `tests/test_more.py` and covers every example above.
- The CHECK command passes.

REPORT: List the files you changed with the line numbers of each change, give the exact CHECK command you ran, and copy the last line of its output.