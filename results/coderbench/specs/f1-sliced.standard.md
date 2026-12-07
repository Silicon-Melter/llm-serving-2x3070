ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools` is a pure-Python library of iterator helpers. `more_itertools/more.py` holds most of them. `sliced(seq, n, strict=False)` (around line 1532) has a full docstring, but its body only raises `NotImplementedError`. It is the sequence-slicing counterpart of `chunked` (around line 215 in the same file). `chunked` works on any iterable and returns lists. `sliced` must use real slicing (`seq[i:i + n]`), so each chunk has the same type as the input (tuple in gives tuples, str gives strs, list gives lists).

FILES: `more_itertools/more.py` (only the body of `sliced`).

CHANGE:
- Replace `raise NotImplementedError` in `sliced` with a working implementation. Keep the signature and docstring exactly as they are.
- Behaviour:
  - Return an iterator that yields `seq[0:n]`, `seq[n:2n]`, `seq[2n:3n]`, … and stops at the first empty slice. An empty `seq` yields nothing.
  - Each yielded item must be the result of slicing `seq` itself. Do not convert it to a tuple or list.
  - When `strict` is False (the default), the last slice may be shorter than `n` (the docstring example gives `[(1, 2, 3), (4, 5, 6), (7, 8)]`).
  - When `strict` is True and `len(seq)` is not a multiple of `n`, raise `ValueError` (message such as `"seq is not divisible by n."`) at the point where the short last slice would be yielded. All earlier full slices must already have been yielded, so the error has to be raised lazily during iteration. When the length is a multiple of `n`, strict mode behaves exactly like non-strict mode.
  - If `n` is negative, raise `ValueError('n must be at least 0')`. This is the same message `chunked` uses, and `tests/test_more.py` around line 76 says the two functions match on this. Raise it eagerly when `sliced(...)` is called, as `chunked` does: validate first, then return the iterator or generator. Do not make `sliced` itself a generator function.
  - With `n == 0`, return without error and yield nothing. Do not loop forever.
- Approach: build a lazy generator of slices from `count(0, n)` (step through the start indices) and stop it with `takewhile` on the slice's **length**. Both `count` and `takewhile` are already imported from `itertools` at the top of the file. Use `len(slice)` for every emptiness and short-slice check. Never use the slice's truth value: numpy-like arrays raise an error when you take their truth value, and `sliced` must support them. For `strict`, wrap that iterator in an inner generator that checks `len(_slice) != n` before yielding each slice.

CONSTRAINTS:
- Do not change the signature, the docstring, any other function, `more_itertools/more.pyi`, `__all__` or the imports. No new dependencies; `itertools` is already imported.
- Follow the existing code style: 4-space indents, single-quoted strings where the file uses them, no type annotations in the `.py` file.
- Do not edit the tests.

TESTS:
- Run `python -m pytest tests/test_more.py -q` and `python -m pytest more_itertools/more.py --doctest-modules -q`. The second command checks the docstring examples.
- If you want to check the new behaviour, you may add your own throwaway cases in a scratch test file that you run with `python -m pytest <file> -q`. Delete that file before you report. Check these cases:
  - `list(sliced((1,2,3,4,5,6), 3)) == [(1,2,3),(4,5,6)]`
  - `list(sliced((1,2,3,4,5,6,7,8), 3)) == [(1,2,3),(4,5,6),(7,8)]`
  - `list(sliced('abcde', 2)) == ['ab','cd','e']` (each chunk is a str)
  - `list(sliced([], 3)) == []`
  - Strict, length divisible by `n`: same output as non-strict.
  - Strict, length not divisible by `n`: `it = sliced((1,2,3,4,5,6,7,8), 3, strict=True)`. `next(it)` returns `(1,2,3)`, `next(it)` returns `(4,5,6)`, then the third `next(it)` raises `ValueError`.
  - `sliced('abc', -1)` raises `ValueError` matching `n must be at least 0` on the call itself, before any iteration.
  - `list(sliced('abc', 0)) == []`, and it finishes immediately.
  - Numpy-like input: a small `Sequence` subclass whose `__getitem__` with a slice returns an object that has `__len__` but raises in `__bool__`. `sliced` must work on it.

DONE WHEN:
- `sliced` no longer raises `NotImplementedError`, and every behaviour listed in CHANGE holds.
- `python -m pytest tests/test_more.py -q` passes with no new failures.
- `python -m pytest more_itertools/more.py --doctest-modules -q` passes, including the `sliced` doctests.
- The only file that differs from the original is `more_itertools/more.py`, and only inside the body of `sliced`.

REPORT:
- The files you changed, which should be only `more_itertools/more.py`.
- The final body of `sliced`, pasted.
- Each test command you ran, exactly as typed, with its full summary output (pass/fail counts and any failure tracebacks).
- Any part of the spec you could not meet, or anything that surprised you (for example, tests that were already failing before your change).