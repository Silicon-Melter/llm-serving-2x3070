ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds the main iterator helpers of the `more_itertools` library. `divide(n, iterable)` splits a sequence into `n` consecutive parts that keep their order. When the length does not divide evenly, the first `r` parts (where `r = len % n`) should each get one extra item. Right now only the first `r - 1` parts get the extra item, so the last items are dropped: `divide(3, [1..7])` loses the `7`. This slice fixes that off-by-one.

FILES: `more_itertools/more.py`, function `divide`, lines 2073-2121 today. The only line to change is line 2118.

READ ONLY: `more_itertools/more.py` lines 2073-2121 only. Use Read with `offset=2073` and `limit=50`. Never read the whole file; it is very large. Do not read any other file.

SIGNATURE: `def divide(n, iterable):` (unchanged)

STEPS:
1. Read `more_itertools/more.py` with offset 2073 and limit 50.
2. Find the loop at lines 2116-2119: `for i in range(1, n + 1):`. Here `i` counts from 1, so the parts are numbered 1, 2, ..., n.
3. Line 2118 is `stop += q + 1 if i < r else q`. Parts 1 through `r` inclusive must get `q + 1` items. Because `i` starts at 1, the comparison has to include `r`. Change `i < r` to `i <= r` and leave the rest of the line as it is.
4. Change nothing else: not the docstring, not the `n < 1` check, not the slicing/tuple logic, not the return value.
5. Run the CHECK command.

EXAMPLES:
- `[list(p) for p in divide(3, [1, 2, 3, 4, 5, 6, 7])]` -> `[[1, 2, 3], [4, 5], [6, 7]]`
- `[list(p) for p in divide(2, [1, 2, 3, 4, 5, 6])]` -> `[[1, 2, 3], [4, 5, 6]]` (even split, which must still work)
- `[list(p) for p in divide(5, [1, 2, 3])]` -> `[[1], [2], [3], [], []]` (edge case: fewer items than parts)
- `[list(p) for p in divide(1, iter([1, 2]))]` -> `[[1, 2]]` (non-sliceable iterator input)
- `divide(0, [1, 2])` -> raises `ValueError('n must be at least 1')` (error case, unchanged)

CONSTRAINTS:
- Edit only line 2118 of `more_itertools/more.py`.
- Do not change the signature, the docstring, the error message, or the return type (a list of iterators).
- Do not add imports, helpers, or dependencies. Do not add or edit test files.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k divide`
This runs the doctests in the `divide` docstring, which already contain the expected outputs above. Success means the last line reports `1 passed` (it may also list deselected items) and shows no failures. Before the fix, this command fails on the `[[1, 2, 3], [4, 5], [6, 7]]` example.

DONE WHEN:
- Line 2118 uses `i <= r` instead of `i < r`, and nothing else in the file changed.
- The CHECK command passes with no failures.

REPORT: List the files changed (expected: `more_itertools/more.py` only), give the exact line before and after the edit, the CHECK command you ran, and the last line of its output.