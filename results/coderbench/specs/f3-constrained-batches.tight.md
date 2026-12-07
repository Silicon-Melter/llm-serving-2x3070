ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator helpers. Each helper is a plain function, and most are generators. `constrained_batches` should group items from an iterable into tuples ("batches") so that the total size of each batch stays within `max_size`, and optionally the item count stays within `max_count`. Right now its body only raises `NotImplementedError`. This slice replaces that body with a working implementation.

FILES: Change only `more_itertools/more.py`, function `constrained_batches`, today at lines 4944-4967. The docstring is lines 4947-4966. The single line to replace is line 4967 (`raise NotImplementedError`).

READ ONLY: Read `more_itertools/more.py` lines 4940-4970, and nothing else. Use the Read tool with `offset=4940` and `limit=31`. Never read the whole file; it is about 5,000 lines long. You do not need to read any test files.

SIGNATURE (keep it exactly as it is, and keep the docstring as it is):
```
def constrained_batches(
    iterable, max_size, max_count=None, get_len=len, strict=True
):
```

STEPS:
1. Delete only the line `raise NotImplementedError` (line 4967). Put the new body in its place, indented 4 spaces, directly after the docstring.
2. The function must be a generator: it uses `yield`. Errors are therefore raised when the caller starts iterating, for example inside `list(...)`. That is expected.
3. Validate the arguments first:
   - If `max_size <= 0`, raise `ValueError('maximum size must be greater than zero')`.
   - If `max_count is not None and max_count <= 0`, raise `ValueError('maximum count must be greater than zero')`.
4. Set up the state for the current batch: an empty list `batch`, `batch_size = 0` and `batch_count = 0`.
5. Loop `for item in iterable:`.
   a. Compute `item_len = get_len(item)`.
   b. If `strict` is true and `item_len > max_size`, raise `ValueError('item size exceeds maximum size')`.
   c. Compute two flags:
      - `reached_count` is true when `max_count is not None and batch_count == max_count`.
      - `reached_size` is true when `batch_size + item_len > max_size`.
   d. If the current batch is non-empty (`batch_count > 0`) and either flag is true, then `yield tuple(batch)`. After that, reset `batch` to an empty list and set `batch_size` and `batch_count` back to 0.
   e. Append `item` to `batch`, add `item_len` to `batch_size`, and add 1 to `batch_count`.
6. After the loop, if `batch` is non-empty, `yield tuple(batch)`.
7. Step 5d only flushes when the batch is non-empty. Because of that, an oversized item when `strict=False` starts a new batch of its own. Later items then go into a fresh batch, because adding them would exceed `max_size` again. An empty iterable yields nothing.

EXAMPLES:
- `list(constrained_batches([b'12345', b'123', b'12345678', b'1', b'1', b'12', b'1'], 10))` → `[(b'12345', b'123'), (b'12345678', b'1', b'1'), (b'12', b'1')]`
- `list(constrained_batches([b'12345', b'123', b'12345678', b'1', b'1', b'12', b'1'], 10, max_count=2))` → `[(b'12345', b'123'), (b'12345678', b'1'), (b'1', b'12'), (b'1',)]`
- `list(constrained_batches([1, 2, 3], 4, get_len=lambda x: x))` → `[(1, 2), (3,)]`
- Edge case: `list(constrained_batches(['12', '1234567', '1'], 5, strict=False))` → `[('12',), ('1234567',), ('1',)]`. Also, `list(constrained_batches([], 5))` → `[]`.
- Error cases:
  - `list(constrained_batches(['123456'], 5))` raises `ValueError`, because the item is too big and `strict` defaults to true.
  - `list(constrained_batches([b'1'], 0))` raises `ValueError`.
  - `list(constrained_batches([b'1'], 5, max_count=0))` raises `ValueError`.

CONSTRAINTS:
- Do not change the signature, the docstring, or any other function in the file.
- Do not add imports and do not add dependencies. Plain Python is enough: `tuple`, a list, and integers.
- Do not create or modify test files.
- Do not leave `NotImplementedError` in the function.

CHECK: Run this command:
`python -m pytest more_itertools/more.py --doctest-modules -q -k constrained_batches`
Success means the last line says `1 passed` (it may also report some number deselected), with no failures and no errors. This runs the two doctest examples in the docstring. The other examples above are not covered by any test, so check them by reading your code carefully against the steps.

DONE WHEN:
- The check command reports `1 passed` with 0 failed.
- The body follows steps 3-6 exactly: both `ValueError` validations, the strict size check, the flush only when the batch is non-empty, and the final flush of a non-empty batch.
- Every result is a tuple, and the function is a generator.
- No other lines in the file have changed.

REPORT: List the files you changed (expected: only `more_itertools/more.py`), the exact check command you ran, and the last line of its output.