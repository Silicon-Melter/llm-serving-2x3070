ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main iterator helpers of the `more_itertools` library. `interleave_evenly` merges several iterables of known length so that each one's items are spread evenly through the output. It uses a Bresenham-style error counter. When there are 3 or more iterables, it starts each error counter at the wrong value, so the shorter iterables come out late. For example, `[[1,2,3,4,5,6,7], ['a','b'], ['x','y']]` currently gives `[1, 2, 'a', 'x', 3, 4, 5, 6, 'b', 'y', 7]` but should give `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]`. With 2 iterables the output is already correct. This slice fixes that starting value and adds regression tests, because no tests exist for this function yet.

FILES:
- `more_itertools/more.py`: function `interleave_evenly`, lines 1319-1385 today. The bug is on one line, line 1370.
- `tests/test_more.py`: add a new test class in the empty gap at lines 1243-1245. That gap is between `class InterleaveLongestTests` (which ends at line 1241) and `class InterleaveRandomlyTests` (which starts at line 1246).

READ ONLY (use Read with `offset` and `limit`; never read a whole file, because both files are very large):
- `more_itertools/more.py`: offset 1319, limit 70 (the whole function).
- `tests/test_more.py`: offset 1204, limit 45 (nearby test classes, to copy their style).
Read nothing else.

SIGNATURE (unchanged): `def interleave_evenly(iterables, lengths=None):`

STEPS:
1. Read `more_itertools/more.py` lines 1319-1388. Find line 1370: `errors = [delta_primary // 2] * len(deltas_secondary)`.
2. The cause: each error counter starts at half the primary length (`delta_primary // 2`). With 2 iterables, half is the right value. With more iterables it must be the primary length divided by the total number of iterables. That number is already stored in the local variable `dims` (line 1354).
3. Change only the divisor on line 1370: replace the literal `2` with `dims`. Keep the integer division `//`. Change nothing else in the function, including the docstring.
4. Read `tests/test_more.py` lines 1204-1248. The test file imports the library as `mi` and uses `TestCase`; both are already imported.
5. At line 1244 (inside the blank gap), add `class InterleaveEvenlyTests(TestCase):`. Leave two blank lines before it and two blank lines after it, before `class InterleaveRandomlyTests`. Give it one test method for each example in EXAMPLES below. Use `self.assertEqual(list(mi.interleave_evenly(...)), expected)`, and use `with self.assertRaises(ValueError):` for the error cases.
6. Run the CHECK command. If a test fails, compare its output with EXAMPLES. Do not change the expected values.

EXAMPLES:
- `interleave_evenly([[1,2,3,4,5,6,7], ['a','b'], ['x','y']])` -> `[1, 2, 'a', 'x', 3, 4, 5, 'b', 'y', 6, 7]` (the bug case)
- `interleave_evenly([[1,2,3,4], [5,6], [7]])` -> `[1, 5, 2, 7, 3, 6, 4]`
- `interleave_evenly([[1,2,3,4,5], ['a','b']])` -> `[1, 2, 'a', 3, 4, 'b', 5]` (2 iterables; must stay the same as today)
- `interleave_evenly([[1,2,3], [4,5], [6,7,8]])` -> `[1, 6, 4, 2, 7, 3, 8, 5]`
- Edge case: `interleave_evenly([])` -> `[]`
- Error case: `interleave_evenly([[1,2], [3]], lengths=[2])` raises `ValueError` (the number of lengths does not match).
- Error case: `interleave_evenly([iter([1,2]), [3]])` raises `ValueError` (the length cannot be determined). Call `list(...)` on the result inside `assertRaises`, because the function is a generator.

CONSTRAINTS:
- In `more.py`, change exactly one line (line 1370). Do not change the signature, the docstring, the error messages, the sorting logic, or any other function.
- Do not add imports or dependencies. In the tests, use only `mi` and `TestCase`, which are already imported.
- Do not change existing tests.
- The only shell command you may run is `python -m pytest ...`.

CHECK: `python -m pytest tests/test_more.py -q -k InterleaveEvenly`
Success means the last line shows `7 passed` (or however many tests you added) with no failures, for example `7 passed, NNN deselected in 0.XXs`.

DONE WHEN:
- Line 1370 of `more_itertools/more.py` divides by `dims` instead of `2`, and nothing else in that file has changed.
- `tests/test_more.py` contains `class InterleaveEvenlyTests(TestCase)` with tests for every EXAMPLE.
- The CHECK command reports all tests passed and 0 failed.

REPORT: List the files you changed (`more_itertools/more.py` with the line number, and `tests/test_more.py` with the line range of the new class), the CHECK command you ran, and the last line of its output.