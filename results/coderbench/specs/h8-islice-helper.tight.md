ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff. The only command you may run is the `python -m pytest ...` command in CHECK.

CONTEXT: `more_itertools.islice_extended` works like `itertools.islice` but also accepts negative start, stop and step. All the real work is done by the generator `_islice_helper(it, s)`. When step is positive and start is negative, it keeps the last `-start` items in a deque called `cache`, counts the total length as `len_iter`, turns start and stop into positive indexes `i` and `j`, and then pops `j - i` items from `cache`. If stop is negative, `j` is computed with the wrong sign. `j` then comes out too large, so the loop pops more items than `cache` holds. Because of this, `list(islice_extended(range(10))[-5:-2])` raises `IndexError: pop from an empty deque` instead of returning `[5, 6, 7]`.

FILES:
- `more_itertools/more.py`: function `_islice_helper`, lines 2722-2830 today. The bug is on line 2748, inside the `if start < 0:` branch (lines 2732-2763).
- `tests/test_more.py`: add one new test class at the end of the file. The file ends at line 7277 today. There are no `islice_extended` tests yet.

READ ONLY (use the Read tool with `offset` and `limit`; never read a whole file, both files are very large):
- `more_itertools/more.py` offset 2722, limit 45 (lines 2722-2766). That is all you need.
- `tests/test_more.py` offset 1, limit 50 (the imports; the module is imported as `mi`, and `TestCase` comes from `unittest`).
- `tests/test_more.py` offset 7249, limit 30 (the last class, to show you the style and where the file ends).
Do not read anything else.

SIGNATURE (unchanged): `def _islice_helper(it, s):`
Do not change `class islice_extended` either.

STEPS:
1. Read `more_itertools/more.py` lines 2722-2766. Find this block (lines 2742-2748):
   - `if stop is None:` → `j = len_iter`
   - `elif stop >= 0:` → `j = min(stop, len_iter)`
   - `else:` → `j = max(len_iter - stop, 0)`   ← line 2748, the bug
2. On line 2748, change only the minus to a plus, so the line reads `j = max(len_iter + stop, 0)`. Reason: `stop` is negative there, so the positive index of the stop is `len_iter + stop`, the same way line 2740 computes `i = max(len_iter + start, 0)`. Clamp at 0 as before. Make no other change in `more.py`.
3. Open `tests/test_more.py` at line 7277, the end of the file. Leave two blank lines, then add `class IsliceExtendedNegativeTests(TestCase):` with one method `test_negative_start_negative_stop`. In that method, use `self.assertEqual` on each case from EXAMPLES 1-4, written as `list(mi.islice_extended(range(10))[START:STOP:STEP])`. For EXAMPLE 5, use `with self.assertRaises(ValueError): list(mi.islice_extended(range(10))[::0])`. You do not need to add any imports.
4. Run the CHECK command.

EXAMPLES (`ie = mi.islice_extended`):
1. `list(ie(range(10))[-5:-2])` -> `[5, 6, 7]` (the bug report)
2. `list(ie(range(10))[-5:-1:2])` -> `[5, 7]`
3. `list(ie(range(10), -4, -1))` -> `[6, 7, 8]`
4. Edge case, stop before start: `list(ie(range(10))[-3:-20])` -> `[]`
5. Error case, step 0: `list(ie(range(10))[::0])` raises `ValueError`

CONSTRAINTS:
- In `more.py`, change exactly one character on line 2748 (`-` becomes `+`). Do not touch any other branch, the comments, the docstring or `islice_extended`.
- Do not add any imports or dependencies.
- Do not edit any existing test. Only add the new class at the end of `tests/test_more.py`.

CHECK: `python -m pytest tests/test_more.py -q -k IsliceExtendedNegative`
Success means the last line reads `1 passed, ... deselected in ...s` with no failures or errors.

DONE WHEN:
- Line 2748 of `more_itertools/more.py` reads `j = max(len_iter + stop, 0)` and nothing else in that file has changed.
- The new test class exists at the end of `tests/test_more.py` and covers all 5 EXAMPLES.
- The CHECK command passes.

REPORT: list the files you changed (expected: `more_itertools/more.py` and `tests/test_more.py`), the exact CHECK command you ran, and the last line of its output.