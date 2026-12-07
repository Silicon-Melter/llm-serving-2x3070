ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools.islice_extended` (in `more_itertools/more.py`) works like `itertools.islice` but also accepts negative start, stop and step. Slicing logic is in the private generator `_islice_helper(it, s)`. When step is positive and start is negative, it keeps the last `-start` items in a deque, works out the iterable's length (`len_iter`), turns start and stop into absolute indexes `i` and `j`, and then pops `j - i` items from the deque. Bug: `list(islice_extended(range(10))[-5:-2])` raises `IndexError: pop from an empty deque` when it should return `[5, 6, 7]`.

FILES:
- `more_itertools/more.py` (the fix)
- `tests/test_more.py` (new regression tests)

CHANGE:
- In `_islice_helper`, go to the branch for `step > 0` and `start < 0`, then to the part labelled "Adjust stop to be positive". When `stop < 0`, the code sets `j` to `len_iter - stop`. Because stop is negative, that is larger than `len_iter`, so `n = j - i` is larger than the number of cached items and `popleft()` runs out. A negative stop should become the absolute index `len_iter + stop`, clamped at 0 as it is now. Change only that expression.
- Leave the other branches alone, including the negative-step branch and the positive-start/negative-stop branch. Don't restructure the function.

CONSTRAINTS:
- Make the smallest fix that solves the problem. Don't change any public signatures or docstrings, and don't change `more_itertools/more.pyi`.
- Don't add dependencies. Match the existing code style.
- Put new tests in a new `IsliceExtendedTests(TestCase)` class in `tests/test_more.py`. Use the existing imports (`mi` is `more_itertools`), and place the class near the other test classes.

TESTS:
- Add tests that check `islice_extended` against plain list slicing, `list(range(n))[s]`, for both the `islice_extended(iterable, start, stop, step)` form and the `islice_extended(iterable)[start:stop:step]` form. Include:
  - The reported case `range(10)[-5:-2]` → `[5, 6, 7]`.
  - Negative start with negative stop and step > 1, e.g. `[-8:-1:3]`.
  - Cases that should be empty: stop at or before start (e.g. `[-2:-5]`), and a negative stop beyond the length (e.g. `[-5:-20]`).
  - A negative start beyond the length (e.g. `[-20:-3]`).
  - An empty iterable.
  - A thorough loop over `n` in 0..6, start and stop in `[None] + range(-8, 9)`, and step in `[None, 1, 2, 3, -1, -2, -3]`. Each result must equal list slicing.
- Run: `python -m pytest tests/test_more.py -q`. This also runs the module doctests, which `tests/test_more.py` loads with `DocTestSuite`.

DONE WHEN:
- `list(islice_extended(range(10))[-5:-2]) == [5, 6, 7]` and `list(islice_extended(range(10), -5, -2)) == [5, 6, 7]`.
- The thorough loop matches list slicing in every case.
- `python -m pytest tests/test_more.py -q` passes with no failures, including the existing tests and doctests.

REPORT:
- The files you changed, and the before and after of the line you changed in `more_itertools/more.py`.
- The names of the new tests.
- The exact test command you ran and its full output, including the summary line.
- Any failures or unexpected behaviour you saw (for example, other parameter combinations that don't match list slicing). Report these; don't fix anything outside this slice.