I found the bug: inside the loop, the `maxsplit == 1` early return comes before the `keep_separator` yield. There are no existing `split_at` tests, so the check will run the doctests. Here is the spec.

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main iterator helpers of the `more_itertools` library. `split_at(iterable, pred, maxsplit, keep_separator)` splits an iterable into lists wherever `pred(item)` is true. If `keep_separator=True`, each separator item should also appear as its own one-item list. There is a bug: when the last allowed split happens (`maxsplit` reaches 1), the function returns before it yields the separator. So `list(split_at('abcde', lambda x: x == 'c', maxsplit=1, keep_separator=True))` gives `[['a', 'b'], ['d', 'e']]` instead of `[['a', 'b'], ['c'], ['d', 'e']]`.

FILES: `more_itertools/more.py`, function `split_at`, lines 1569-1610 today (the docstring is lines 1570-1591 and the body is lines 1592-1610).

READ ONLY: `more_itertools/more.py` lines 1569-1611 only. Use the Read tool with `offset=1569` and `limit=43`. Never read the whole file, because it is very large. Do not open any other file.

SIGNATURE: `def split_at(iterable, pred, maxsplit=-1, keep_separator=False):` (unchanged)

STEPS:
1. Read lines 1569-1611 as described above. Inside the `for item in it:` loop, find the `if pred(item):` block. Today it does these things in this order:
   a. `yield buf`
   b. `if maxsplit == 1:` yield `list(it)` and `return`
   c. `if keep_separator:` yield `[item]`
   d. `buf = []`
   e. `maxsplit -= 1`
2. Move step (c), the two lines `if keep_separator:` and `yield [item]`, so that it comes right after `yield buf` and before `if maxsplit == 1:`. The new order is a, c, b, d, e. Keep the indentation exactly the same as the surrounding lines in that block. Do not change any other line of the body.
3. Add one doctest to the docstring, right after the existing `keep_separator=True` example (the one whose expected output ends `['b'], ['a']]`) and before the closing `"""`. Leave one blank line before it, and indent it 8 spaces like the other examples:
   - line: `>>> list(split_at('abcde', lambda x: x == 'c', maxsplit=1, keep_separator=True))`
   - next line (expected output): `[['a', 'b'], ['c'], ['d', 'e']]`
   - then one blank line before the closing `"""`.
4. Run the CHECK command.

EXAMPLES:
- `list(split_at('abcde', lambda x: x == 'c', maxsplit=1, keep_separator=True))` -> `[['a', 'b'], ['c'], ['d', 'e']]` (the bug case)
- `list(split_at('abcdcba', lambda x: x == 'b', maxsplit=1, keep_separator=True))` -> `[['a'], ['b'], ['c', 'd', 'c', 'b', 'a']]`
- `list(split_at('abcdcba', lambda x: x == 'b', keep_separator=True))` -> `[['a'], ['b'], ['c', 'd', 'c'], ['b'], ['a']]` (unchanged)
- `list(split_at(range(10), lambda n: n % 2 == 1, maxsplit=2))` -> `[[0], [2], [4, 5, 6, 7, 8, 9]]` (unchanged, no separator)
- Edge case: `list(split_at('abc', lambda x: x == 'b', maxsplit=0, keep_separator=True))` -> `[['a', 'b', 'c']]` (maxsplit=0 means no split; unchanged)
- Edge case: `list(split_at('', lambda x: True, maxsplit=1, keep_separator=True))` -> `[[]]`

This function has no error cases.

CONSTRAINTS:
- Change only the `split_at` function in `more_itertools/more.py`. Do not touch `split_before`, `split_after` or anything else.
- Keep the signature, the `maxsplit == 0` early return and the existing docstring examples exactly as they are.
- No new imports, no helper functions, no new dependencies. The fix is only a reordering of existing lines plus one docstring example.
- Do not create or edit test files.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k split_at`
Success means the last line reads `1 passed` (other tests may show as deselected, which is fine), with no failures and no errors. If a test fails, compare the doctest's expected output with your docstring text character by character (spaces, quotes and brackets), and check the order of the lines from STEP 2.

DONE WHEN:
- In the `if pred(item):` block, the `keep_separator` yield comes before the `maxsplit == 1` check.
- The new doctest from STEP 3 is in the docstring.
- The CHECK command reports `1 passed` with 0 failed.
- Nothing outside `split_at` has changed.

REPORT: List the files you changed (it should be only `more_itertools/more.py`), the exact CHECK command you ran, and the last line of its output.