I've read the stub, the imports and the matching `chunked` code. Here is the spec:

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` holds many helper functions for working with iterables. `sliced(seq, n, strict=False)` splits a sliceable sequence (list, tuple, str, range, ...) into consecutive pieces of length `n` by slicing it. Right now the function body only raises `NotImplementedError`. This slice replaces that body with a working one. The function `chunked` in the same file does the same job for any iterable, and `sliced` must work the same way: same negative-`n` error, same strict-mode behaviour.

FILES: `more_itertools/more.py`, function `sliced`, lines 1532-1552. The docstring is lines 1533-1551. Line 1552 is `raise NotImplementedError`, and it is the only line you replace.

READ ONLY (use Read with `offset` and `limit`; never read a whole file, because `more.py` is very large):
- `more_itertools/more.py` lines 1532-1553: the `sliced` stub you will edit.
- `more_itertools/more.py` lines 215-250: `chunked`. This is the model to copy for structure, the negative-`n` check and the strict-mode wrapper.
- `more_itertools/more.py` lines 11-27: the `itertools` imports. `count` and `takewhile` are already imported.
Do not read anything else.

SIGNATURE: `def sliced(seq, n, strict=False):` (unchanged)

STEPS:
1. Leave line 1532 (the `def` line) and the docstring (lines 1533-1551) exactly as they are. Delete only line 1552, `raise NotImplementedError`, and write the new body in its place.
2. First line of the body: if `n < 0`, raise `ValueError('n must be at least 0')` right away. This happens when `sliced` is called, not when the result is iterated, just like lines 234-235 of `chunked`.
3. Build a lazy iterator of slices:
   - Use a generator expression that, for each `i` from `count(0, n)` (that is, 0, n, 2n, ...), produces `seq[i : i + n]`.
   - Wrap it in `takewhile(len, ...)` so it stops at the first empty slice.
   - Call this `iterator`. Do not convert the slices to lists or tuples. Each slice keeps the type of `seq`: slicing a tuple gives tuples and slicing a str gives strs.
   - Because of `takewhile`, `n == 0` gives an empty result and an empty `seq` gives an empty result.
4. If `strict` is true, define an inner generator function `ret()` the same way as `chunked` (lines 242-248):
   - Loop over `iterator` and call each item `_slice`.
   - If `len(_slice) != n`, raise `ValueError('seq is not divisible by n.')`.
   - Otherwise `yield _slice`.
   - After defining it, `return ret()`.
   The error must come only while iterating, after all the full slices have been yielded and before the short last slice would be yielded.
5. Otherwise (`strict` is false), `return iterator`.
6. Do not add imports. `count` and `takewhile` are already imported from `itertools`.

EXAMPLES:
- `list(sliced((1, 2, 3, 4, 5, 6), 3))` -> `[(1, 2, 3), (4, 5, 6)]`
- `list(sliced((1, 2, 3, 4, 5, 6, 7, 8), 3))` -> `[(1, 2, 3), (4, 5, 6), (7, 8)]`
- `list(sliced('abcde', 2))` -> `['ab', 'cd', 'e']`
- Edge cases: `list(sliced([], 3))` -> `[]`, and `list(sliced([1, 2], 0))` -> `[]`
- Error, strict: `it = sliced((1, 2, 3, 4, 5, 6, 7, 8), 3, strict=True)`. Calling `next(it)` twice returns `(1, 2, 3)` and then `(4, 5, 6)`. The third `next(it)` raises `ValueError('seq is not divisible by n.')`.
- Error, negative n: `sliced([1, 2, 3], -1)` raises `ValueError('n must be at least 0')` right away, before any iteration.

CONSTRAINTS:
- Do not change the signature, the docstring or any other function in the file.
- Do not add imports or dependencies. Use only `count` and `takewhile`, which are already imported.
- Do not edit any test files.
- Keep the result lazy: return an iterator or generator, not a list.

CHECK: `python -m pytest more_itertools/more.py --doctest-modules -q -k sliced`
Success means the last line says `1 passed` (deselected items may also be reported) and shows no failures or errors.

DONE WHEN:
- The `NotImplementedError` line is gone, and `sliced` gives the results shown in every EXAMPLE above.
- With strict mode, the `ValueError` comes only during iteration, after the full slices.
- A negative `n` raises `ValueError('n must be at least 0')` right when `sliced` is called.
- The CHECK command passes.

REPORT: List the files you changed (it should be only `more_itertools/more.py`), the exact CHECK command you ran, and the last line of its output.