I've checked the stub, its docstring, and how the tests run. Here's the spec.

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator utilities. Each function's docstring contains doctests. The function `set_partitions` is a stub that only raises `NotImplementedError`. It must yield every way to split the input items into unordered groups ("blocks"). Its docstring sets the exact output order. Optionally, it filters by number of blocks (`k`) and by block size (`min_size`, `max_size`).

FILES: `more_itertools/more.py`, function `set_partitions`, lines 3534-3573 today. Only replace line 3573 (`raise NotImplementedError`). Lines 3534-3572 (the signature and docstring) stay unchanged.

READ ONLY: `more_itertools/more.py` lines 3534-3575, and nothing else. Use Read with `offset=3534` and `limit=42`. Never read the whole file; it is over 5,000 lines. You do not need to open any other file.

SIGNATURE: `def set_partitions(iterable, k=None, min_size=None, max_size=None):` (unchanged)

STEPS:
1. Delete the line `raise NotImplementedError` (line 3573). Put the new body in its place, indented 4 spaces, directly after the docstring's closing `"""`.
2. Turn the input into a list: `L = list(iterable)`. Store `n = len(L)`.
3. If `k` is not None:
   - If `k < 1`, raise `ValueError("Can't partition in a negative or zero number of groups")`.
   - Otherwise, if `k > n`, `return`. The function yields nothing in that case.
4. Fill in the size limits. If `min_size` is None, set it to `0`. If `max_size` is None, set it to `n`. If `min_size > max_size`, `return` so that nothing is yielded.
5. Define a nested generator `set_partitions_helper(L, k)`. It yields every partition of list `L` into exactly `k` blocks. Each partition is a list of lists. The steps below are its body, and the order of the yields matters:
   - Let `n = len(L)`.
   - If `k == 1`: yield `[L]` (a single block holding everything).
   - Else if `n == k`: yield a list containing a one-item list for each element, in order (`[[x] for x in L]`).
   - Otherwise:
     - Split the list into its first element `e` and the rest `M` (`e, *M = L`).
     - (a) For each partition `p` from `set_partitions_helper(M, k - 1)`: yield `[[e]] + p`. Here `e` is in a block of its own, placed first.
     - (b) Then, for each partition `p` from `set_partitions_helper(M, k)`, and for each index `i` from 0 to `len(p) - 1` in increasing order, yield a new list equal to `p` except that block `i` is replaced by `[e] + p[i]`. Build it as `p[:i] + [[e] + p[i]] + p[i + 1:]`. Do not mutate `p`.
6. Define a filter test. A partition is kept only if every block `b` in it satisfies `min_size <= len(b) <= max_size`.
7. If `k` is None: loop `kk` from 1 to `n` inclusive, in increasing order. For each value, yield every partition from `set_partitions_helper(L, kk)` that passes the filter. When `n == 0`, this loop does nothing, so an empty input yields nothing.
8. Otherwise, yield every partition from `set_partitions_helper(L, k)` that passes the filter.
9. Use `yield`/`yield from` everywhere so that the function stays a generator. The `ValueError` therefore appears when the caller starts iterating, which is correct.

EXAMPLES (each block is shown joined as a string, as in the docstring):
- `set_partitions('abc', 2)` -> `['a','bc']`, `['ab','c']`, `['b','ac']` (exactly this order)
- `set_partitions('abc')` -> `['abc']`, `['a','bc']`, `['ab','c']`, `['b','ac']`, `['a','b','c']`
- `set_partitions('abc', max_size=2)` -> `['a','bc']`, `['ab','c']`, `['b','ac']`, `['a','b','c']`
- Edge cases: `list(set_partitions('abc', 4))` -> `[]`; `list(set_partitions([]))` -> `[]`; `list(set_partitions('abc', min_size=3, max_size=2))` -> `[]`
- Error case: `list(set_partitions('abc', 0))` -> raises `ValueError`. Negative `k` raises it too.

CONSTRAINTS:
- Do not change the signature, the docstring, or any other function or line in the file.
- Do not add imports or dependencies. Plain lists and the nested helper are enough.
- Do not edit `more_itertools/more.pyi` or any test file.
- Blocks must be lists, and each partition must be a list of lists.

CHECK: `python -m pytest more_itertools/more.py --doctest-modules -q -k set_partitions`
Success means the last line reads `1 passed` (it may also mention deselected tests) and shows no failures or errors. If it fails, compare the printed output order with STEPS 5(a) and 5(b), which must run in that order.

DONE WHEN:
- The CHECK command reports `1 passed` and `0 failed`.
- The behaviour matches every case in EXAMPLES, including the `ValueError` for `k < 1` and the empty results.
- Line 3573 is the only part of the file that changed.

REPORT: List the files you changed (it should only be `more_itertools/more.py`), the exact CHECK command you ran, and the last line of its output.