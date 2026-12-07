ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools` is a library of iterator helpers. `minmax` (in `more_itertools/more.py`, starting around line 4859) returns `(smallest, largest)` in one pass. It reads items two at a time, compares the pair to each other, and then compares only the smaller one with `lo` and only the larger one with `hi`. A bug report shows `minmax([5, 2, 3, 3, 4])` returns `(3, 5)` instead of `(2, 5)`, and a user says results with `key=` were sometimes wrong. I reviewed the function and found two separate bugs: one in each branch.

FILES:
- `more_itertools/more.py` (the `minmax` function only)
- `tests/test_more.py` (add a new test class; there are no `minmax` tests in it now)

CHANGE:
1. `key is None` branch, the `else:` arm of the pair loop (the case `x <= y`): the guard that updates `lo` compares `x` with `hi`. It must compare `x` with `lo`, so `lo` changes only when `x < lo`. Right now any `x` below the current max overwrites `lo`, even when it is larger than the current min.
2. `key` branch, the `if y_key < x_key:` arm: when `hi` is updated to `x`, `hi_key` is set to `y_key`. It must be set to `x_key`. Because of this, `hi_key` can get out of step with `hi`, and later comparisons then give a wrong max.
3. Make no other logic changes. The rest of the function is correct as it stands, including:
   - the `zip_longest(it, it, fillvalue=lo)` pairing
   - the empty-input and `default` handling
   - the strict `<` comparisons, which keep the documented tie behaviour

CONSTRAINTS:
- Keep the function signature, the docstring and the existing doctest examples as they are.
- Keep both branches. Do not merge the `key is None` path into the key path; it is kept separate for speed.
- No new dependencies. Follow the existing style: unittest `TestCase` classes in `tests/test_more.py`, imported as `mi`, and the same formatting.
- Do not touch `more_itertools/more.pyi`, the docs or any other function.

TESTS:
- Add a `MinMaxTests(TestCase)` class to `tests/test_more.py`. Cover:
  - `mi.minmax([5, 2, 3, 3, 4]) == (2, 5)`, the regression from the report
  - inputs of odd and even length, single-element input, and the varargs form, e.g. `mi.minmax(4, 2, 6) == (2, 6)`
  - a key-branch regression where the bad `hi_key` gives a wrong max. One example with `key=lambda v: v`: `[0, 5, 1, 3, 4]` returns the wrong max before the fix. Check that it fails against the old code by reasoning it through, or choose a similar input that does.
  - `key=str` on `[5, 30]` gives `(30, 5)`
  - empty input raises `ValueError`, and `default=` is returned for empty input
  - a brute-force check: for many small lists (e.g. all lists of length 0–6 over values 0–3 from `itertools.product`, skipping empty ones), the result matches `(min(xs), max(xs))`. Run this check both with no key and with `key=lambda v: -v`; with that key the expected result is `(max(xs), min(xs))`.
- Run: `python -m pytest tests/test_more.py -q`
- Also run the doctests: `python -m pytest --doctest-modules more_itertools/more.py -q`

DONE WHEN:
- Both bugs are fixed and the change is limited to those two expressions in `minmax`.
- The new `MinMaxTests` pass, and the regression tests would fail on the original code.
- All of `tests/test_more.py` passes, and the doctests in `more_itertools/more.py` pass.

REPORT:
- The files you changed, with a short description of each edit (old expression → new expression for the two fixes).
- The names of the new tests.
- The exact test commands you ran and their full final summary output (pass/fail counts). If anything fails, include the failure output and do not hide it.