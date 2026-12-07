ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator helpers. `distinct_permutations(iterable, r=None)` should yield each distinct permutation exactly once. Its body currently only raises `NotImplementedError`. Your job is to write the body so it matches its docstring. It must never generate duplicate permutations and then filter them out. It must also work when the items are not hashable (for example lists) or cannot be sorted against each other (for example a mix of `int` and `str`).

FILES: Change only `more_itertools/more.py`, function `distinct_permutations`, lines 752-798 today. Line 752 is the `def` line, lines 753-797 are the docstring, and line 798 is `raise NotImplementedError`. Replace only line 798. Do not change the docstring.

READ ONLY:
- `more_itertools/more.py` lines 752-798 (the function and its docstring): use Read with offset 752 and limit 47.
- `more_itertools/more.py` lines 1-60 (the imports, if you want to check them): use Read with offset 1 and limit 60.
- Read nothing else. Do not read any whole file, because `more.py` is several thousand lines long.

SIGNATURE: `def distinct_permutations(iterable, r=None):` (keep it exactly as it is)

STEPS:
1. Replace line 798 (`raise NotImplementedError`) with the body described in steps 2-8. Make it a generator function, so it uses `yield`.
2. Copy the input with `items = list(iterable)` and set `n = len(items)`. If `r is None`, set `r = n`. If `r < 0` or `r > n`, `return` immediately, yielding nothing.
3. Split the items into groups of equal items: `groups` is a list of lists, and each inner list holds items that compare equal with `==`.
   - Sortable case: inside `try:`, call `items.sort()`. If that succeeds, walk the sorted list once. Start a new group whenever an item is not `==` to the first item of the current group. Otherwise append the item to the current group. The groups then come out in sorted order.
   - Unsortable case: in `except TypeError:`, keep `items` in its original order. For each item, scan the existing groups and append the item to the first group whose first element `== item`. If no group matches, start a new group `[item]`. Do not use dicts, sets or `hash()`, because the items may be unhashable.
4. Build `remaining = [len(g) for g in groups]` (how many items of each group are still unused) and `current = [None] * r` (the group index chosen for each output position).
5. Define a nested recursive generator `fill(pos)`:
   - If `pos == r`, build one output tuple. Make a fresh list `taken = [0] * len(groups)`. For each group index `g` in `current`, take the item `groups[g][taken[g]]` and then add 1 to `taken[g]`. Yield `tuple(...)` of the taken items and return. This gives the k-th use of a group in a tuple the k-th original member of that group, which keeps objects like `1` and `True` in input order.
   - Otherwise loop `g` over `range(len(groups))` in increasing order. If `remaining[g] > 0`, do the following: subtract 1 from `remaining[g]`, set `current[pos] = g`, `yield from fill(pos + 1)`, then add 1 back to `remaining[g]`.
6. Finish with `yield from fill(0)`.
7. Check your work against these facts:
   - Choosing among groups rather than individual items is what prevents duplicates. Never call `itertools.permutations` and never use a `set` of results.
   - Trying groups in increasing index order makes the output lexicographically sorted whenever the input was sortable.
   - When `r == 0`, `fill(0)` yields exactly one `()`, which is correct.
8. Do not add imports. Nothing new is needed.

EXAMPLES:
- `list(distinct_permutations([1, 0, 1]))` -> `[(0, 1, 1), (1, 0, 1), (1, 1, 0)]` (already in sorted order)
- `list(distinct_permutations([1, 0, 1], r=2))` -> `[(0, 1), (1, 0), (1, 1)]`
- `list(distinct_permutations(range(3), r=2))` -> `[(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]`
- Unsortable: `list(distinct_permutations([1, True, '3']))` -> `[(1, True, '3'), (1, '3', True), ('3', 1, True)]`
- Unhashable: `list(distinct_permutations([[1], [1], [2]]))` -> `[([1], [1], [2]), ([1], [2], [1]), ([2], [1], [1])]`
- Edge cases: `list(distinct_permutations([1, 2], r=0))` -> `[()]`; `list(distinct_permutations([1, 2], r=3))` -> `[]`; `list(distinct_permutations([]))` -> `[()]`; `list(distinct_permutations([1, 2], r=-1))` -> `[]` (no exception).

CONSTRAINTS:
- Change only the body of `distinct_permutations`. Do not touch the docstring, the signature, other functions, the imports, the tests, or `more.pyi`.
- Add no new dependencies and no new imports. Plain lists and loops are enough.
- Do not generate duplicates and then filter them out: no `permutations(...)`, no `set(...)` of results, no `unique_everseen`.
- Do not hash the items (no dict or set keyed by item).

CHECK: Run this command:
`python -m pytest --doctest-modules more_itertools/more.py tests/test_recipes.py -q -k "distinct_permutations or Multinomial"`
Success means the last line reads like `N passed, M deselected in ...s`, with N at least 2 and no `failed` or `error`. The doctest for `distinct_permutations` and the `MultinomialTests` test (which counts distinct permutations of words such as 'honolulu') must both pass.

DONE WHEN:
- `raise NotImplementedError` is gone, and the body follows steps 2-8.
- The CHECK command reports only passes.
- All the EXAMPLES above hold. You can trust the algorithm here, because you may not run anything other than pytest.

REPORT: List the files changed (it should be only `more_itertools/more.py`), the exact CHECK command you ran, and the last line of its output.