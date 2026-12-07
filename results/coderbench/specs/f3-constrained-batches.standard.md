ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools` is a pure-Python library of iterator utilities. In `more_itertools/more.py`, `constrained_batches` is exported, documented and type-stubbed (`more_itertools/more.pyi`), but its body only raises `NotImplementedError`. This slice adds the real implementation so it matches its docstring and the 11.2.0 changelog entry ("raises `ValueError` for a nonpositive *max_count*").

FILES:
- `more_itertools/more.py` (only the body of `constrained_batches`, around line 4944)
- `tests/test_more.py` (add a new `ConstrainedBatchesTests` TestCase class. There are no tests for this function yet.)

CHANGE:
Replace the `raise NotImplementedError` with a generator that yields tuples of items:
1. Validation:
   - Raise `ValueError` if `max_size <= 0`.
   - Raise `ValueError` if `max_count` is not `None` and `max_count <= 0`.
   - Since this is a generator function, these errors may surface on the first `next()`/`list()` call, which is acceptable.
2. Walk the iterable once. Keep the current batch (a list), its total size, and its item count. For each item, compute `item_len = get_len(item)`.
   - If `strict` is true and `item_len > max_size`, raise `ValueError`.
   - If the current batch is non-empty and either (a) adding the item would make the total size greater than `max_size`, or (b) the batch already holds `max_count` items (when `max_count` is not `None`), yield the current batch as a tuple and start a new empty batch.
   - Then add the item to the batch, whether it is the new one or the existing one.
3. After the loop, yield the remaining batch as a tuple if it is non-empty.
4. Consequences to preserve:
   - A batch whose total size equals `max_size` exactly is allowed.
   - An empty iterable yields nothing.
   - With `strict=False`, an oversized item goes into a batch on its own. Any items that come after it start a new batch, because the size check fails.
   - Never yield an empty tuple.
   - Consume the input lazily, one item at a time. Do not materialize the whole iterable.

CONSTRAINTS:
- Do not change the signature, the docstring, `__all__`, the `.pyi` stub, or any other function.
- Use the standard library only and add no new imports unless they are truly needed.
- Match the surrounding code style: 4-space indentation, single-quoted strings, short `ValueError` messages.

TESTS:
- Run `python -m pytest tests/test_more.py -q`. It includes the module doctests (via `DocTestSuite`), so the two docstring examples must pass.
- Add tests to `ConstrainedBatchesTests` in `tests/test_more.py` covering:
  - the basic docstring example
  - the `max_count=2` docstring example
  - an empty input, which gives `[]`
  - a batch that exactly fills `max_size`
  - a custom `get_len` (e.g. `get_len=lambda x: x` over ints)
  - `strict=True` with an oversized item, which raises `ValueError`
  - `strict=False` with an oversized item, which yields it alone in its own batch, with neighbours in separate batches
  - `max_size` of 0 and of a negative number, which raise `ValueError` when consumed with `list()`
  - `max_count` of 0 and of -1, which raise `ValueError`
  - `max_count=1`, where every item is its own batch
  - an input that is a one-shot iterator (e.g. `iter([...])`), to show it works on non-sequences
  - batches are tuples
- Finally run `python -m pytest tests -q` to confirm nothing else broke.

DONE WHEN:
- `constrained_batches` no longer raises `NotImplementedError`.
- Both docstring examples produce exactly the outputs shown.
- All the new tests pass.
- `python -m pytest tests -q` passes with no new failures.

REPORT:
- The files you changed.
- A short description of the implementation.
- The exact test commands you ran, with their full final output (pass/fail counts).
- Any behaviour you were unsure about.