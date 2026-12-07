ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds many small iterator helpers. `chunked_even(iterable, n)` should split an iterable into lists of about `n` items each. It must use as few lists as possible (each list has at most `n` items), and list lengths may differ by at most 1, with the longer lists first. Today the function body only raises `NotImplementedError`. This slice replaces it with a lazy generator that also works on infinite iterators.

FILES: `more_itertools/more.py`, function `chunked_even`, lines 4617-4630. Only replace line 4630 (`raise NotImplementedError`). Keep the docstring on lines 4618-4629 exactly as it is.

READ ONLY:
- `more_itertools/more.py` lines 4617-4631 (the function you will change).
- `more_itertools/more.py` lines 11-29 (imports: `islice` and `ceil` are already imported).
Use Read with offset and limit. Never read the whole file, because it is over 5000 lines. Do not open any other files.

SIGNATURE: `def chunked_even(iterable, n):` (do not change it)

STEPS:
1. Make the function a generator: its body must contain `yield`. Keep the docstring as the first statement.
2. Validation: if `n < 1`, raise `ValueError('n must be at least 1')`. Because the function is a generator, this error happens on the first `next()` call. That is expected.
3. Create `iterator = iter(iterable)`.
4. Compute `min_buffer = (n - 1) * (n - 2)`. For n=1 and n=2 this is 0. Items held back in this reserve make it possible to split the final tail evenly.
5. Prefill: `buffer = list(islice(iterator, min_buffer))`.
6. Streaming phase: loop over the remaining items of `iterator`. Append each item to `buffer`. Right after each append, check whether `len(buffer) == min_buffer + n + 1`. If so, yield a new list `buffer[:n]` and then delete those items with `del buffer[:n]`. Only take items from `iterator` one at a time inside this loop, never in larger batches. This keeps the function lazy, and the infinite-iterator case depends on it.
7. When the iterator is exhausted, let `length = len(buffer)`. If `length == 0`, return.
8. Tail phase, using integer arithmetic only:
   a. `num_lists = ceil(length / n)` (or `-(-length // n)`).
   b. `full_size = ceil(length / num_lists)`.
   c. `partial_size = full_size - 1`.
   d. `num_full = length - partial_size * num_lists`, which is the number of lists of size `full_size`.
   e. Yield `num_full` consecutive slices of `buffer` of length `full_size`, starting at index 0.
   f. If `partial_size > 0`, yield the remaining items as consecutive slices of length `partial_size`, starting at index `num_full * full_size` and continuing to the end of `buffer`.
9. Every yielded value must be a new `list`, such as a slice of `buffer`. Never yield `buffer` itself.

EXAMPLES:
- `list(chunked_even([1, 2, 3, 4, 5, 6, 7], 3))` -> `[[1, 2, 3], [4, 5], [6, 7]]`
- `list(chunked_even('ABCD', 3))` -> `[['A', 'B'], ['C', 'D']]`
- `list(chunked_even('ABCDEFGH', 3))` -> `[['A', 'B', 'C'], ['D', 'E', 'F'], ['G', 'H']]`
- `list(chunked_even('AB', 5))` -> `[['A', 'B']]`; edge case: `list(chunked_even([], 3))` -> `[]`
- Infinite input: `it = chunked_even(itertools.count(), 2)`, then `next(it)` -> `[0, 1]` and `next(it)` -> `[2, 3]`. It must not hang.
- Error: `list(chunked_even([1, 2], 0))` -> raises `ValueError`

CONSTRAINTS:
- Change nothing outside the body of `chunked_even`. Do not add imports, because `islice` and `ceil` are already imported at the top of the file. Do not add new dependencies or helper functions. Do not edit `__all__`, and do not edit or add tests.
- Do not change the existing docstring. It is run as a doctest and must keep passing.

CHECK: `python -m pytest --doctest-modules more_itertools/more.py -q -k chunked_even`
Success means the last line reads `1 passed, ... deselected` with no failures or errors.

DONE WHEN:
- The CHECK command reports 1 passed and 0 failed.
- All the EXAMPLES above behave exactly as listed, including the infinite input producing results lazily and `n=0` raising `ValueError`.
- `NotImplementedError` no longer appears in `chunked_even`.
- Only lines inside `chunked_even` in `more_itertools/more.py` changed.

REPORT: List the files changed (expected: only `more_itertools/more.py`), the exact CHECK command you ran, and the last line of its output.