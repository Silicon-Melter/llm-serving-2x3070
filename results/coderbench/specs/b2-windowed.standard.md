ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main iterator utilities of the `more_itertools` library. `windowed(seq, n, fillvalue=None, step=1)` (around `more_itertools/more.py:1027`) yields width-`n` tuples over an iterable, moving forward `step` items at a time and filling a short final window with `fillvalue`. When `step > n` it yields an extra window made only of fill values: `list(windowed([1, 2, 3, 4, 5, 6], 2, step=3))` returns `[(1, 2), (4, 5), (None, None)]` but should return `[(1, 2), (4, 5)]`. This slice fixes that bug.

FILES:
- `more_itertools/more.py` (the fix)
- `tests/test_more.py` (new regression tests)

CHANGE:
- Root cause: after the first full window, the function builds `padding = (fillvalue,) * (step - 1)` and adds it to the end of the remaining input. The deque has `maxlen=n`, so the last window should never need more than `n - 1` fill values. When `step > n`, `step - 1` fill values are too many. They let `islice(filler, step - 1, None, step)` reach one more stop position after the real data runs out, and that window is entirely `fillvalue`.
- Fix: limit the padding to `min(step - 1, n - 1)` fill values. When `step <= n` nothing changes (`step - 1` fill values, as now). When `step > n`, use `n - 1`. Change only this padding calculation and update the comment above it to match. Leave the rest of the function as it is: the first-window handling, the `map(window.append, ...)` filler and the `islice` loop.
- Behaviour after the fix (default `fillvalue=None`):
  - `windowed([1,2,3,4,5,6], 2, step=3)` → `[(1, 2), (4, 5)]`
  - `windowed([1,2,3,4,5,6,7], 2, step=3)` → `[(1, 2), (4, 5), (7, None)]` (a real partial window is still filled)
  - `windowed([1,2,3,4,5,6,7,8], 2, step=3)` → `[(1, 2), (4, 5), (7, 8)]`
  - `windowed([1,2,3,4,5], 2, step=3)` → `[(1, 2), (4, 5)]`
  - `windowed([1,2,3,4,5,6], 3, fillvalue='!', step=2)` → `[(1, 2, 3), (3, 4, 5), (5, 6, '!')]` (unchanged, from the docstring)
  - `windowed([1,2,3,4,5], 3)` → `[(1, 2, 3), (2, 3, 4), (3, 4, 5)]` (unchanged)
  - `windowed([1,2,3], 4)` → `[(1, 2, 3, None)]` (unchanged)
  - `windowed([], 3)` → `[]` (unchanged)

CONSTRAINTS:
- Keep the function signature, the docstring examples, the `ValueError` checks and the lazy, streaming behaviour (do not turn the input into a list or tuple).
- No new imports or dependencies. Follow the existing style: 4-space indent, single-quoted strings, short comments.
- Do not change any other function in `more_itertools/more.py`, including `windowed_complete`.
- In `tests/test_more.py`, add a new `class WindowedTests(TestCase):` with a docstring `"""Tests for ``windowed()``"""`. Put it next to the existing `WindowedCompleteTests` class (around `tests/test_more.py:5020`). Use the module's existing `mi.` alias. Do not change any existing tests.

TESTS:
- Add tests to `WindowedTests` covering:
  - the bug case and the other `step > n` cases listed under CHANGE (no extra window; a real partial window still gets filled; a custom `fillvalue` such as `'!'` with `step > n` also produces no all-filler window)
  - `step == n` (e.g. `windowed([1,2,3,4,5], 2, step=2)` → `[(1, 2), (3, 4), (5, None)]`)
  - the unchanged cases (`step=1`, `step < n`, window larger than the input, empty input)
  - `ValueError` for `n=0` and for `step=0`
- Run:
  - `python -m pytest tests/test_more.py -q -k "Windowed"`
  - `python -m pytest tests/test_more.py -q`
  - `python -m pytest tests -q`

DONE WHEN:
- `list(mi.windowed([1, 2, 3, 4, 5, 6], 2, step=3)) == [(1, 2), (4, 5)]`.
- All the cases listed under CHANGE and TESTS pass.
- The full `tests` suite passes with no new failures.
- The only change in `more_itertools/more.py` is the padding calculation and its comment.

REPORT:
- The files you changed, with a short description of each change (include the new padding expression).
- The names of the tests you added.
- Each test command you ran, with the final summary line of its output (passed/failed counts). If anything failed, give the full failure output.