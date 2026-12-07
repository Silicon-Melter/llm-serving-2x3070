ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools` is a library of iterator building blocks. `more_itertools/more.py` holds the main functions, and their docstrings are run as doctests. `set_partitions` (around line 3534) has a complete docstring, but its body only raises `NotImplementedError`. This slice replaces that body so the function produces every set partition of the input (an unordered split into non-empty blocks), with optional filters for the number of blocks and the size of each block.

FILES:
- `more_itertools/more.py` (only the body of `set_partitions`)

CHANGE:
Replace `raise NotImplementedError` in `set_partitions(iterable, k=None, min_size=None, max_size=None)` with a generator implementation that does the following:

1. Read the input into a list `L` once, with length `n`. Each item counts as distinct by position, so do not deduplicate.
2. Check `k`:
   - If `k` is not None and `k < 1`, raise `ValueError("Can't partition in a negative or zero number of groups")`. Because the function is a generator, the error is raised on the first `next()`, not when the function is called. That is expected.
   - If `k` is not None and `k > n`, yield nothing.
3. Set the size bounds: if `min_size` is None, use 0. If `max_size` is None, use `n`. If `min_size > max_size`, yield nothing.
4. Write a recursive helper that yields every partition of a list `L` into exactly `k` blocks. Each partition is a `list` of `list`s. Its cases, in this order:
   - If `k == 1`, yield `[L]`, a single block holding all items in their original order.
   - Else, if `len(L) == k`, yield one singleton block per item, in order.
   - Otherwise, split off the first element `e` and call the rest `M`:
     a. For each partition `p` of `M` into `k-1` blocks, yield `[[e]] + p`, so `e` is its own block at the front.
     b. Then, for each partition `p` of `M` into `k` blocks, and for each index `i` from 0 to `len(p)-1`, yield a copy of `p` where block `i` becomes `[e] + p[i]` and the other blocks stay where they are.
   Build new lists for every result. Do not mutate a list you have already yielded or one the caller may hold.
5. Main generator:
   - If `k` is None, loop over block counts from 1 to `n` inclusive, in increasing order, and yield each helper partition.
   - Otherwise, yield the helper partitions for the given `k` only.
   - In both cases, yield a partition only if every block satisfies `min_size <= len(block) <= max_size`.
6. Edge cases that follow from the above:
   - Empty input with `k=None` yields nothing.
   - Empty input with `k >= 1` yields nothing, because `k > n`.
   - `k == n` yields exactly one partition: all singletons in input order.

The output order must match the docstring exactly. For `'abc'` with `k=2`, the order is `[a|bc]`, `[ab|c]`, `[b|ac]`. With no `k`, the order is `[abc]`, then the three 2-block partitions in that same order, then `[a|b|c]`. The recursion described above produces this order. Do not sort or reorder the output.

CONSTRAINTS:
- Do not change the docstring, the signature, or anything outside the body of `set_partitions`. Leave `more_itertools/more.pyi` unchanged; its signature is already correct.
- No new imports or dependencies. Plain Python is enough. Defining the helper as a nested function is fine.
- Follow the existing code style: 4-space indentation, single-quoted strings where practical, line length 79 or less.

TESTS:
- Run `python -m pytest tests/test_more.py -q`. This includes the module doctests through `load_tests` in `tests/test_more.py`, so the docstring examples for `set_partitions` must pass.
- You may add a `SetPartitionsTests` class to `tests/test_more.py`, using `unittest.TestCase` like the neighbouring tests. Cover:
  - The number of partitions of `range(n)` for n = 0..6 with `k=None`: 0, 1, 2, 5, 15, 52, 203. For n ≥ 1 these are the Bell numbers; empty input gives 0.
  - The number of partitions for a fixed `k`, which should match Stirling numbers of the second kind. For example, n=5 gives 15 for k=2, 25 for k=3 and 10 for k=4.
  - Every partition uses each input position exactly once, and no partition appears twice (compare as sets of frozensets of indices).
  - `k=0` and `k=-1` raise `ValueError` when you call `list(...)`.
  - `k > n` gives `[]`.
  - `k == n` gives a single partition made of singletons in input order.
  - Inputs with duplicates, such as `'aab'`, are not deduplicated: `'aab'` gives 5 partitions with `k=None`.
  - `min_size`/`max_size` filtering, including `min_size > max_size` giving `[]`, and `min_size=2` on `'abc'` giving only `[['a', 'b', 'c']]`.
  - A generator or iterator input, not only a list or string.

DONE WHEN:
- `set_partitions` no longer raises `NotImplementedError`, and its output matches the docstring examples exactly, including order.
- All the behaviour listed under CHANGE holds.
- `python -m pytest tests/test_more.py -q` passes with no failures, including the doctests and any tests you added.

REPORT:
- The files you changed and a short summary of each change.
- The exact test command you ran and the final summary line of its output (passed/failed counts). If anything failed, include the failure output.
- Anything you found ambiguous, and how you resolved it.