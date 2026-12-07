ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` contains the main collection of iterator helpers in the `more_itertools` library. `distinct_permutations(iterable, r=None)` (around line 752) has a complete docstring, but its body only raises `NotImplementedError`. This slice replaces that body so the function yields each distinct permutation exactly once. It must do this efficiently, without generating duplicates and then filtering them out. `tests/test_recipes.py` (`multinomial` test) and the doctests already depend on it.

FILES: `more_itertools/more.py` (only the body of `distinct_permutations`; you may add private nested helper functions inside it).

CHANGE:
Implement the behaviour the docstring describes:
1. Materialize `iterable` into a list once. Let `size = len(items)`. If `r is None`, set `r = size`.
2. **r edge cases:**
   - `r == 0` yields exactly one empty tuple `()`.
   - `r > size` yields nothing.
   - Negative `r` yields nothing. Do not raise.
   - An empty iterable with `r=None` yields one `()`. This matches `set(permutations([]))`.
3. **Sortable inputs:** try `items.sort()`. If it succeeds, produce permutations directly from the sorted list, in lexicographic (sorted) order.
   - Full length (`r == size`): use the classic "next lexicographic permutation" algorithm (Narayana Pandita / `std::next_permutation`):
     - Yield the current tuple.
     - Find the largest `i` with `A[i] < A[i+1]`. If there is none, stop.
     - Find the largest `j` with `A[i] < A[j]`.
     - Swap `A[i]` and `A[j]`, then reverse `A[i+1:]`.

     This naturally skips duplicates.
   - Partial (`0 < r < size`): use a variant of the same algorithm that treats `A[:r]` as the head and `A[r:]` as the tail. Keep the tail sorted. Each step yields `tuple(head)`, then advances to the next lexicographic r-prefix:
     - If some tail element is greater than the last head element, swap the smallest such element into the last head position.
     - Otherwise, find the rightmost head position `i` that can be increased using a larger element from the remaining head or tail elements. Swap in the smallest element greater than `A[i]`, then rebuild positions after `i` from the smallest remaining elements so the tail is sorted again.
     - Stop when no such `i` exists.

     Each r-prefix must be produced exactly once, in sorted order.
4. **Unsortable inputs** (`sort` raises `TypeError`), for example a mix of `str` and `int`, or unhashable items like lists or dicts:
   - Map each item to an integer key: `items.index(item)`, the index of its first equal element. This uses only `==`, so it works for unhashable items.
   - Run the same sortable algorithm on the sorted list of those integer keys.
   - Translate each produced key tuple back to actual objects. For each key, keep a `collections.defaultdict(list)` of the original items with that key and cycle through them with `itertools.cycle`. This makes equal-but-non-identical items (like `1` and `True`) behave as the docstring example shows. Those items are treated as one value, and output tuples contain the original objects.
   - Do not use `set`, `dict` keyed by the items, or hashing of the items.
5. **No duplicate filtering:** never generate permutations with `itertools.permutations` and dedupe them. Never use a seen-set either.
6. The number of results for full length must equal `multinomial(*counts)`. For `r=2` on `[1, 0, 1]`, the result must be `[(0, 1), (1, 0), (1, 1)]`. For `range(3), r=2`, the result is all 6 ordered pairs.
7. Returning a generator, or an iterator built from inner generator functions, is fine. Yield new tuples, not the mutable working list.

CONSTRAINTS: Follow the existing code style: plain Python, no type hints in this file, and helpers that are already imported (`defaultdict`, `cycle`, `partial` are already imported at the top of `more.py`). Do not add new imports from outside the standard library and add no new dependencies. Do not change the docstring, the signature, `__all__`, or any other function. Do not edit test files.

TESTS:
- Run `python -m pytest tests/test_more.py -q` (includes the module doctests via `DocTestSuite`) and `python -m pytest tests/test_recipes.py -q` (includes the `multinomial` vs `distinct_permutations` check).
- Also verify these behaviours. Use a throwaway test file only if you delete it before finishing, or check them in your reasoning against the code. They must hold:
  - `sorted(distinct_permutations([1, 0, 1]))` gives `[(0,1,1),(1,0,1),(1,1,0)]`. Output is already in sorted order for sortable input.
  - For words such as `'mississippi'`, `'aabbcc'` and `'abcd'`, and every `r` in `0..len+1`, the output equals `sorted(set(permutations(word, r)))` exactly, both order and contents, with no duplicates.
  - `r=0` gives `[()]`. `r > n` gives `[]`. `r=-1` gives `[]`. `distinct_permutations([])` gives `[()]`.
  - Unhashable input: `[[1], [2], [1]]` gives 3 results, each made of the original list objects.
  - Unsortable input: `[1, 2, '3']` gives 6 results. `[1, True, '3']` gives 3 results.
  - Mixed unsortable input with `r`: `[1, '1', 1]` with `r=2` gives 3 results.

DONE WHEN: Both test commands pass with no failures. The function no longer raises `NotImplementedError`. Every behaviour listed in TESTS holds. No duplicate filtering is used anywhere in the implementation. The only file changed is `more_itertools/more.py`, and only inside `distinct_permutations`.

REPORT: Report the following:
- Files changed, which should be only `more_itertools/more.py`.
- A short description of the algorithm you used for the full-length case, the partial-`r` case and the unsortable case.
- The exact test commands you ran and their final output lines (pass/fail counts).
- Any behaviour from TESTS that you could not confirm.