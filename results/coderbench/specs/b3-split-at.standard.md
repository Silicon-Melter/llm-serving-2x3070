ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` defines `split_at(iterable, pred, maxsplit=-1, keep_separator=False)` (around line 1569). It yields lists of items split wherever `pred(item)` is true. `maxsplit` caps the number of splits. `keep_separator=True` also yields each separator as its own one-item list. A bug report says the two options don't work together: `list(split_at('abcde', lambda x: x == 'c', maxsplit=1, keep_separator=True))` returns `[['a', 'b'], ['d', 'e']]` but should return `[['a', 'b'], ['c'], ['d', 'e']]`.

FILES:
- `more_itertools/more.py` (the fix)
- `tests/test_more.py` (new regression tests)

CHANGE:
- Cause: in the loop inside `split_at`, when `pred(item)` is true, the code yields `buf`. Then it checks `if maxsplit == 1:`, yields `list(it)` and returns. The `if keep_separator: yield [item]` step comes after that check, so it never runs on the last allowed split and the separator is lost.
- Fix: move the steps so that on every split, including the last one, the order is:
  1. yield `buf`
  2. if `keep_separator`, yield `[item]`
  3. only then do the `maxsplit == 1` early exit, which yields the rest of the iterator as one list and returns.
- Leave everything else as it is: the `maxsplit == 0` shortcut, the `maxsplit -= 1` bookkeeping, and the final `yield buf`.
- Expected results after the fix:
  - `split_at('abcde', c=='c', maxsplit=1, keep_separator=True)` → `[['a','b'], ['c'], ['d','e']]`
  - `split_at('abcdcba', x=='b', maxsplit=2, keep_separator=True)` → `[['a'], ['b'], ['c','d','c'], ['b'], ['a']]`
  - `split_at('abcbd', x=='b', maxsplit=1, keep_separator=True)` → `[['a'], ['b'], ['c','b','d']]`. The second `b` stays inside the remainder.
  - `split_at('abc', x=='c', maxsplit=1, keep_separator=True)` → `[['a','b'], ['c'], []]`. This matches what you get without maxsplit.
  - With `maxsplit=0` and `keep_separator=True`, the output is still the whole input as one list.

CONSTRAINTS:
- Keep the change small and limited to the body of `split_at`. Do not change its signature, its defaults, or how it behaves when `keep_separator=False`, with or without `maxsplit`.
- Keep the existing docstring examples as they are, since they run as doctests. You may add one docstring example showing `maxsplit` used with `keep_separator=True`.
- Do not change any other function, including `split_before`, `split_after` and `split_when`.
- No new dependencies. Follow the existing style: 4-space indent, single quotes.

TESTS:
- Add a `SplitAtTests(TestCase)` class to `tests/test_more.py`, next to the existing `SplitBeforeTest` (around line 1552). Follow that class's style: `mi.split_at`, compare with `assertEqual`, use `subTest` for loops. It should cover:
  - the exact case from the bug report
  - `maxsplit` greater than 1 with `keep_separator=True`
  - more separators in the input than `maxsplit` allows, so later separators stay inside the remainder
  - a separator as the last item with `maxsplit=1, keep_separator=True`
  - `maxsplit=0` with `keep_separator=True`
  - for a few `maxsplit` values (-1, 0, 1, 2, 3, 10), the same input with `keep_separator=False` gives the same result as before the fix (the existing docstring examples are the reference)
  - an empty iterable for maxsplit in -1..3, with and without `keep_separator`, gives `[[]]`
- Run: `python -m pytest tests/test_more.py -q`. This also runs the `more_itertools.more` doctests through `load_tests`.
- Also run: `python -m pytest tests/ -q`

DONE WHEN:
- The bug-report call returns `[['a', 'b'], ['c'], ['d', 'e']]`.
- All the new `SplitAtTests` pass.
- `python -m pytest tests/ -q` passes with no failures and no errors, including the doctests.
- The diff touches only the `split_at` body (plus an optional docstring example) in `more_itertools/more.py`, and the new test class in `tests/test_more.py`.

REPORT:
- A list of the files you changed and a short description of each change.
- The before and after of the reordered lines in `split_at`.
- The names of the new test methods.
- The exact command `python -m pytest tests/ -q` and its full final summary line, plus any failures or errors with their output.