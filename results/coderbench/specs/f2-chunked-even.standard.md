Checked the stub, the test layout, and the doctest setup. Here is the spec:

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is the main module of `more_itertools`, a library of helper functions that build on `itertools`. `chunked_even(iterable, n)` is exported in `__all__`, documented in `docs/api.rst`, and typed in `more_itertools/more.pyi` as `(Iterable[_T], int) -> Iterator[list[_T]]`. Its body currently only raises `NotImplementedError`. This slice implements it so it matches its docstring: like `chunked`, but the chunk lengths are balanced so they differ by at most one item.

FILES:
- `more_itertools/more.py`: only the body of `chunked_even` (around line 4617).
- `tests/test_more.py`: add a new `ChunkedEvenTests(TestCase)` class next to `ChunkedTests`.

CHANGE:
Replace the `raise NotImplementedError` body of `chunked_even` with a generator implementation. Leave the signature and docstring as they are.

Required behaviour, where L is the total number of items and n ≥ 1:
- Yield lists (not tuples or iterators) holding the items in their original order. Concatenating all chunks must give back the input exactly.
- The number of chunks is `ceil(L / n)`, the same count `chunked(iterable, n)` gives.
- No chunk is longer than `n`, and any two chunk lengths differ by at most 1.
- Longer chunks come first, then shorter ones. Example: `chunked_even([1..7], 3)` gives `[[1, 2, 3], [4, 5], [6, 7]]`, and 10 items with n=3 give lengths 3, 3, 2, 2.
- An empty iterable yields nothing (`[]`).
- If `n >= L`, yield one chunk with all items.
- `n == 1` yields one-item lists.
- The input may be any iterable, including a one-shot iterator or generator, so don't call `len()` on the input.
- The docstring names no error cases. Don't add new validation or custom error messages for `n <= 0`. That behaviour is out of scope; just make sure it can't hang forever (raising some exception is fine).

Approach (work it out yourself; don't copy from elsewhere):
- Call `iter()` on the input. Keep a lookahead buffer of about `(n - 1) * (n - 2)` items, which can be filled with `islice`. Then keep pulling items, and each time the buffer holds `n` items beyond that lookahead reserve, yield a full chunk of `n` from the front and remove it from the buffer.
- This works because if at least that many items are left, the leftover can always be split into chunks of size `n` and `n - 1` only. Those early full-size chunks are therefore always correct, and long inputs stream with bounded memory.
- When the iterator runs out, split the remaining buffer of length m:
  - `k = ceil(m / n)` chunks
  - `full = ceil(m / k)`
  - `partial = full - 1`
  - the number of full-size chunks is `m - partial * k`
  - yield the full-size chunks first, then the partial ones.
- Watch for `partial == 0` (for example m=1 or n=1) and for an empty buffer.
- `islice`, `chain` and the other `itertools` names are already imported at the top of `more.py`. `ceil` comes from `math` and is imported too.

CONSTRAINTS:
- Only use the standard library and what `more.py` already imports. No new dependencies or imports from outside the stdlib.
- Don't change the signature, the docstring, `__all__`, `more.pyi`, the docs, or any other function.
- Follow the existing code style: 4-space indent, single quotes, about 79-column lines.
- The function must stay a lazy generator. Nothing should be consumed until the first `next()`.

TESTS:
Run:
- `python -m pytest tests/test_more.py -q` (must pass with no new failures)
- `python -m pytest --doctest-modules more_itertools/more.py -q -k chunked_even` (runs the docstring example; pytest does not run the doctests in `test_more.py`'s `load_tests` by default)

Add `ChunkedEvenTests` to `tests/test_more.py` covering:
- the docstring example (7 items, n=3)
- empty input → `[]`
- `n=1`
- `n` equal to and greater than the length (one chunk)
- lengths that divide evenly, for example 9 items with n=3 → three chunks of 3
- a brute-force property check: for every L from 0 to about 60 and n from 1 to about 12:
  - the flattened output equals the input
  - the number of chunks is `ceil(L/n)`
  - max length ≤ n and max − min ≤ 1
  - lengths never increase from one chunk to the next
  - every chunk is a `list`
- input given as a generator, not a list
- laziness: with an infinite source such as `itertools.count()` and n=5, taking the first few chunks with `islice` must finish and give chunks of length 5 with consecutive values

DONE WHEN:
- `chunked_even` no longer raises `NotImplementedError`, and every behaviour listed under CHANGE holds.
- The docstring example passes under `--doctest-modules`.
- `python -m pytest tests/test_more.py -q` passes, including the new `ChunkedEvenTests`, and has no new failures compared with before your change.
- No files other than the two listed were modified.

REPORT:
- The list of files changed, with a short summary of the change in each.
- The exact commands you ran and their full final summary lines, for example `N passed in Xs`. Include any failures or errors word for word.
- Any behaviour you were unsure about (for example what happens with `n <= 0`) and what you decided.