ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.interleave_evenly` (in `more_itertools/more.py`, around lines 1319–1385) merges several iterables so each one's items are spread evenly through the output. It uses a Bresenham-style error accumulator: the longest iterable is the "primary" axis, and every other iterable is "secondary", with its own error counter. When there are three or more iterables, the shorter ones are placed unevenly. For example, `list(interleave_evenly([[1, 2, 3, 4, 5, 6, 7], ['a', 'b'], ['x', 'y']]))` returns `[1, 2, 'a', 'x', 3, 4, 5, 6, 'b', 'y', 7]` when it should return `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]`. With two iterables the output is already correct.

FILES:
- `more_itertools/more.py` (the fix)
- `tests/test_more.py` (new regression tests)

CHANGE:
- The cause is the initial value of the secondary error counters. The line `errors = [delta_primary // 2] * len(deltas_secondary)` hard-codes a divisor of 2. That divisor should be the number of iterables (`dims`, which the function already computes). With two iterables `dims == 2`, which is why that case is correct today. Change only this initialisation so every error counter starts at `delta_primary // dims`.
- Leave the rest of the algorithm alone: the descending sort, the primary/secondary split, the per-step `errors[i] -= delta`, and the "yield when negative, then add `delta_primary`" step.
- Check by hand: with lengths 7, 2, 2 the errors start at 7 // 3 = 2. That gives `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]`.

CONSTRAINTS:
- Make the smallest possible change in `more.py`. Do not change the function signature, the error messages or the early return for empty input. Do not touch `more.pyi`.
- All existing docstring examples must still pass unchanged. That includes `[1, 6, 4, 2, 7, 3, 8, 5]` for `[[1, 2, 3], [4, 5], [6, 7, 8]]`, which the fix does not affect because 3 // 2 == 3 // 3.
- No new dependencies. Follow the existing code style in `tests/test_more.py` (unittest `TestCase` classes).

TESTS:
- `tests/test_more.py` has no `interleave_evenly` tests yet. Add a new class `InterleaveEvenlyTests(TestCase)` near the other interleave test classes, with at least these tests:
  1. The bug-report case: `[[1, 2, 3, 4, 5, 6, 7], ['a', 'b'], ['x', 'y']]` must give `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]`.
  2. A two-iterable case that must stay the same: `([1, 2, 3, 4, 5], ['a', 'b'])` must give `[1, 2, 'a', 3, 4, 'b', 5]`.
  3. The `lengths=` keyword with a non-sized iterable, for example the `combinations` docstring example.
  4. Error handling: a `ValueError` when lengths cannot be determined, and a `ValueError` when the number of lengths does not match the number of iterables.
  5. Empty input: `list(interleave_evenly([]))` must equal `[]`.
- Run `python -m pytest tests/test_more.py -q`. This file also runs the module doctests through `load_tests`.

DONE WHEN:
- The bug-report input gives `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]`.
- All tests in `tests/test_more.py` pass, including the doctests and the new `InterleaveEvenlyTests`.
- The only change in `more_itertools/more.py` is the error-initialisation line.

REPORT:
- The files you changed, with a one-line summary of each change.
- The exact line changed in `more_itertools/more.py`, showing before and after.
- The names of the new test methods.
- The exact test command you ran and the final summary line of its output (pass/fail counts). If anything failed, include the full failure output.