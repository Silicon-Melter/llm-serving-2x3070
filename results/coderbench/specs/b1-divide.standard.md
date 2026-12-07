ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.divide(n, iterable)` (in `more_itertools/more.py`, around lines 2073–2121) splits an iterable into `n` contiguous parts and keeps their order. When the length doesn't divide evenly by `n`, the first `len % n` parts should each get one extra item. Right now one item is lost: `[list(p) for p in divide(3, [1, 2, 3, 4, 5, 6, 7])]` returns `[[1, 2], [3, 4], [5, 6]]`, but it should return `[[1, 2, 3], [4, 5], [6, 7]]`. This is an off-by-one error in the slice-boundary loop.

FILES:
- `more_itertools/more.py` (the fix)
- `tests/test_more.py` (new regression tests)

CHANGE:
- In `divide`, the loop is `for i in range(1, n + 1)` and adds `q + 1` to `stop` only when `i < r` (where `q, r = divmod(len(seq), n)`). Because `i` starts at 1, only `r - 1` parts get the extra item, so the last `r - 1`... in total one item per call is dropped whenever `r > 0`. Fix the condition so that exactly the first `r` parts get `q + 1` items and the rest get `q` items. The parts must still cover `seq` contiguously, in order, with no gaps or overlaps.
- Keep the fix minimal: correct the comparison, or make the loop index and comparison consistent. Don't restructure the function.
- In `tests/test_more.py`, add a `DivideTest(TestCase)` class right before the existing `class DistributeTest` (around line 2126), in the same style (`mi.divide`, `self.assertEqual`, `self.assertRaises`). It should cover:
  - invalid `n` (0 and -1) raises `ValueError`
  - even division: `divide(2, [1..6])` gives `[[1,2,3],[4,5,6]]`
  - uneven division: `divide(3, [1..7])` gives `[[1,2,3],[4,5],[6,7]]`, and `divide(3, [1..8])` gives `[[1,2,3],[4,5,6],[7,8]]`
  - `n` larger than the length: `divide(5, [1,2,3])` gives `[[1],[2],[3],[],[]]`
  - non-sliceable input, e.g. a generator or `iter(range(10))` with `n=3`, gives `[[0,1,2,3],[4,5,6],[7,8,9]]`
  - an invariant loop: for lengths 0–12 and `n` 1–6, the concatenated parts equal the input list, there are exactly `n` parts, and the part sizes differ by at most 1, with larger parts first.

CONSTRAINTS:
- Don't change the signature, the docstring, the `ValueError` for `n < 1`, the handling of sliceable vs. non-sliceable input, or the return type (a list of iterators).
- Don't change any other function.
- No new dependencies or imports.
- Follow the existing code style.

TESTS:
- Run `python -m pytest tests/test_more.py -q -k "Divide or Distribute"` and then the full `python -m pytest tests/test_more.py -q`.
- Note: the docstring examples are only loaded through a unittest `load_tests` hook, so pytest probably won't run them. That is why the explicit `DivideTest` cases above are required. Also run `python -m pytest --doctest-modules more_itertools/more.py -q` and report the result (if it fails for reasons unrelated to `divide`, report that rather than fixing it).

DONE WHEN:
- `divide(3, [1, 2, 3, 4, 5, 6, 7])` gives `[[1, 2, 3], [4, 5], [6, 7]]`.
- No items are lost or duplicated for any length or `n >= 1`.
- All new `DivideTest` tests pass.
- `tests/test_more.py` has no new failures compared with before your change.

REPORT:
- The files you changed and a short description of the one-line fix (old vs. new condition).
- The names of the tests you added.
- Each test command you ran, with its final summary line (passed/failed counts), plus the full output of any failures.