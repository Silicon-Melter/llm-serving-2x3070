ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/recipes.py` holds small iterator helpers. One of them, `consume(iterator, n)`, should advance an iterator by exactly `n` items. Right now it advances by `n + 1`. This is why `more_itertools.replace` (in `more_itertools/more.py`) drops items after a match when `window_size > 1`: after a match it calls `consume(windows, window_size - 1)` and skips one window too many. Other functions that call `consume` have the same problem. Fix it in `consume` only. Do not change `replace`.

FILES: `more_itertools/recipes.py`, function `consume`, lines 163-200. The line to change is line 200.

READ ONLY:
- `more_itertools/recipes.py` lines 163-200, the `consume` function and its doctest. Use Read with `offset=163` and `limit=38`.
- Optional, for context only: `more_itertools/more.py` lines 3478-3505, the body of `replace`. Use Read with `offset=3478` and `limit=28`.
- Never read a whole file. Both files are very large. Do not open any other files.

SIGNATURE: `def consume(iterator, n=None):` (unchanged)

STEPS:
1. Read `more_itertools/recipes.py` lines 163-200.
2. Look at line 200: `next(islice(iterator, n, n + 1), None)`. Calling `next` on `islice(iterator, n, n + 1)` pulls `n` items to skip and then pulls one more item to return. That makes `n + 1` items in total, which is the bug.
3. Change only the stop argument of that `islice` call, from `n + 1` to `n`. The line should still use `next(..., None)` on an `islice(iterator, n, n)`. An empty slice that starts at position `n` advances the iterator by exactly `n` items and returns nothing. The comment on line 199 ("advance to the empty slice starting at position n") already describes this.
4. Leave the `n is None` branch (the `deque(iterator, maxlen=0)` part), the docstring, and the comments as they are.
5. Run the CHECK command.

EXAMPLES:
- `i = iter(range(10)); next(i); consume(i, 3); next(i)` -> `4` (today it gives `5`)
- `consume(i, 0)` on `iter([1, 2, 3])`, then `next(i)` -> `1` (edge case: no items are consumed)
- `i = iter(range(3)); consume(i, 5); next(i)` -> raises `StopIteration` (asking for more items than remain is fine)
- `list(replace([0, 1, 2, 5, 0, 1, 2, 5], lambda *a: a == (0, 1, 2), [3, 4], window_size=3))` -> `[3, 4, 5, 3, 4, 5]`
- `consume(iter([1]), -1)` -> raises `ValueError` from `islice`, the same as before (error case; do not add any handling for it)

CONSTRAINTS:
- Change only line 200 of `more_itertools/recipes.py`. Do not edit `more.py`, the `.pyi` stub files, or the tests.
- `islice` and `deque` are already imported in `recipes.py`. Do not add any imports or dependencies.
- The signature and the `n=None` behaviour (consume everything) must stay the same.

CHECK:
`python -m pytest --doctest-modules more_itertools/recipes.py more_itertools/more.py tests/test_recipes.py tests/test_more.py -q -k "consume or replace or side_effect"`
Success means the last line says `N passed` (and possibly `M deselected`) with no `failed` or `error`. Before the fix, the doctests `more_itertools.recipes.consume` and `more_itertools.more.replace` fail.

DONE WHEN:
- Line 200 uses `islice(iterator, n, n)`, and nothing else in the repository has changed.
- The CHECK command passes with 0 failures.

REPORT: List the files you changed (it should be only `more_itertools/recipes.py`), the exact CHECK command you ran, and the last line of its output.