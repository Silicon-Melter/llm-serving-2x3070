ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.windowed(seq, n, fillvalue=None, step=1)` yields tuples of width `n` from an iterable. Each new window starts `step` items after the previous one. When the iterable runs out, missing slots in the last window are filled with `fillvalue`. Bug: when `step > n`, the function yields an extra last window that has no real items in it. Example: `list(windowed([1, 2, 3, 4, 5, 6], 2, step=3))` returns `[(1, 2), (4, 5), (None, None)]` but it should return `[(1, 2), (4, 5)]`. This slice fixes that bug and adds a doctest that covers it.

FILES: `more_itertools/more.py`, function `windowed`, lines 1027-1079 today (the docstring is lines 1028-1053; the code is lines 1054-1079).

READ ONLY: Read `more_itertools/more.py` with the Read tool using `offset=1025` and `limit=58`. That covers lines 1025-1082. Read nothing else. Never read the whole of `more.py`; it is several thousand lines long. Do not open any test files.

SIGNATURE: `def windowed(seq, n, fillvalue=None, step=1):` (unchanged)

STEPS:
1. Read the range given above. Find this line (about line 1074):
   `padding = (fillvalue,) * (step - 1)`
   Cause of the bug: the code adds `step - 1` fill values after the iterator, then takes every `step`-th append. The padding only has to be long enough to finish a last window that already holds at least one real item. A window is only `n` wide, so it never needs more than `n - 1` fill values. When `step > n`, `step - 1` fill values is too many, and the extra ones complete a window made only of fill values.
2. Change only the padding length. The new length is `n - 1` when `step >= n`, and `step - 1` otherwise (in other words, the smaller of `step - 1` and `n - 1`). Write it as a conditional expression or with `min(...)`. Do not change any other line of code.
3. Update the comment above that line (about lines 1072-1073) so it says the padding is at most `n - 1` fill values, enough to finish a last partial window but never enough to make a window of only fill values.
4. In the docstring, right after the existing `step=2` example (the block that ends with `[(1, 2, 3), (3, 4, 5), (5, 6, '!')]`, about line 1043), add one blank line and then a new doctest example with the same 8-space indentation:
   `        >>> list(windowed([1, 2, 3, 4, 5, 6], 2, step=3))`
   `        [(1, 2), (4, 5)]`
5. Run the CHECK command.

EXAMPLES (all must hold after the fix):
- `list(windowed([1, 2, 3, 4, 5, 6], 2, step=3))` -> `[(1, 2), (4, 5)]` (the bug case)
- `list(windowed([1, 2, 3, 4, 5, 6, 7], 2, step=3))` -> `[(1, 2), (4, 5), (7, None)]` (edge case: the last window still holds one real item and must still be yielded)
- `list(windowed([1, 2, 3, 4, 5, 6], 3, fillvalue='!', step=2))` -> `[(1, 2, 3), (3, 4, 5), (5, 6, '!')]` (step < n, same as before)
- `list(windowed([1, 2, 3, 4, 5], 3))` -> `[(1, 2, 3), (2, 3, 4), (3, 4, 5)]` (unchanged)
- `list(windowed([1, 2, 3], 2, step=0))` -> raises `ValueError('step must be >= 1')` (error case, unchanged)

CONSTRAINTS:
- Change only `more_itertools/more.py`, and only inside `windowed`: the padding line, its comment, and the one new docstring example.
- Keep the signature, the `ValueError` checks, the first-window logic, and the `filler`/`islice` loop exactly as they are.
- Use only names that are already used in this function (`deque`, `islice`, `chain`, plus the built-in `min`). Do not add imports or dependencies.
- Do not edit any other function, including `windowed_complete`.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k windowed`
Success means the last line reports passed tests and no failures, for example `2 passed, ... deselected in ...s`. It runs the doctests of `windowed` and `windowed_complete`. If anything says `failed`, compare the failing output with EXAMPLES and fix only the padding line or the doctest text.

DONE WHEN:
- The padding length is `min(step - 1, n - 1)`, written either way.
- The new doctest `list(windowed([1, 2, 3, 4, 5, 6], 2, step=3))` -> `[(1, 2), (4, 5)]` is in the docstring.
- The CHECK command shows 0 failed.
- Nothing outside the `windowed` function changed.

REPORT: List the file(s) you changed (it should only be `more_itertools/more.py`). Give the exact CHECK command you ran and paste its last line of output.