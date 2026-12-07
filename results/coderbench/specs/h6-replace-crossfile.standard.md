ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.replace` (in `more_itertools/more.py`, around line 3446) slides a window over the iterable. When the predicate matches, it yields the substitutes and then calls `consume(windows, window_size - 1)` to skip the windows that overlap the match. The bug is not in `replace`. It is in the shared helper `consume` in `more_itertools/recipes.py` (around line 163). When `n` is given, `consume` uses `next(islice(iterator, n, n + 1), None)`, which advances the iterator by n+1 items instead of n. In the reported case that drops the `5` after each match. Other callers of `consume(it, n)` are hit by the same off-by-one, for example `seekable.seek` in `more.py` (around line 3155), which overshoots when it seeks past the cache. The docstring example `consume(i, 3)` followed by `next(i)` → `4` should also fail today.

FILES: `more_itertools/recipes.py` (the fix). `tests/test_recipes.py` and `tests/test_more.py` (new regression tests).

CHANGE:
- In `consume` in `more_itertools/recipes.py`, change the `n is not None` branch so that it advances the iterator by exactly `n` items, or to exhaustion if fewer remain. Keep the C-speed `islice` approach: use the empty slice that starts at position `n`, as the existing comment describes, so no extra item is pulled. `n=0` must consume nothing. The `n is None` branch (zero-length deque) stays as it is.
- Do not change `replace`, `seekable`, or any other caller. They are correct once `consume` is correct.

CONSTRAINTS: Keep the function signature, the docstring, and `recipes.pyi` unchanged. No new dependencies or imports. Keep the existing code style. The change should be minimal, ideally one line in `consume`.

TESTS:
- Run `python -m pytest tests/test_recipes.py tests/test_more.py -q` and, to cover the doctests if they're collected, `python -m pytest more_itertools/recipes.py more_itertools/more.py --doctest-modules -q`.
- Add tests to `tests/test_recipes.py` (a new `ConsumeTests(TestCase)` class) covering:
  - `consume(iter(range(10)), 3)` followed by `next` returns `3`.
  - `n=0` consumes nothing, so `next` returns the first item.
  - `n` larger than the remaining length exhausts the iterator with no error.
  - `n=None` exhausts the iterator.
- Add tests to `tests/test_more.py` (a new `ReplaceTests(TestCase)` class, or inside an existing replace test class if one exists) covering:
  - `list(mi.replace([0, 1, 2, 5, 0, 1, 2, 5], lambda *a: a == (0, 1, 2), [3, 4], window_size=3))` == `[3, 4, 5, 3, 4, 5]`.
  - With `window_size=2`, replacing a pair keeps the next item.
  - With `count=1` and `window_size>1`, only the first match is replaced and the rest is kept.
  - `window_size=1` behaviour is unchanged.
- Add one test for `seekable.seek(k)` on a fresh `seekable(iter(range(10)))`: after the seek, `next` returns `k`.

DONE WHEN: `consume(it, n)` advances by exactly `n`. The reported `replace` call returns `[3, 4, 5, 3, 4, 5]`. All new tests pass. The full `tests/test_recipes.py` and `tests/test_more.py` runs pass, and the doctests in `recipes.py` and `more.py` pass.

REPORT: List the files changed with a one-line summary of each change. Give the exact pytest commands you ran and their full final summary output (pass/fail counts). If any test fails, include its name and failure output, say whether it fails without your change too, and explain why.