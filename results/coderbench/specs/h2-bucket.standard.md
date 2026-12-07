ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` provides extra iterator building blocks on top of `itertools`. The class `bucket` (around line 1138) has its full docstring, but its `__init__` only raises `NotImplementedError`. `bucket` wraps one iterable and splits it lazily into child iterators by a key function. It caches items it has pulled from the source but not yet used. This slice makes `bucket` behave exactly as its docstring and its type stub in `more_itertools/more.pyi` (lines 259–268) describe.

FILES:
- `more_itertools/more.py` (only the `bucket` class body)
- `tests/test_more.py` (add a new `BucketTests` test class)

CHANGE:
Replace the `NotImplementedError` stub with a working class that has this public interface (it must match the stub):
- `__init__(self, iterable, key, validator=None)`
  - Store `iter(iterable)` and `key`.
  - Store a cache: a `collections.defaultdict(collections.deque)` that maps each key value to the items pulled from the source but not yet given out. `defaultdict` and `deque` are already imported at the top of more.py.
  - If `validator` is None, store a validator that accepts every value (for example `lambda x: True`).
- Private helper `_get_values(self, value)`: a generator that yields, in their original order, the items of the source whose `key(item) == value`. Logic:
  - Loop forever. If the cache for `value` is not empty, pop items from its left side and yield them.
  - Otherwise, pull items from the source one at a time:
    - When the source is exhausted, return.
    - Compute `item_value = key(item)`.
    - If `item_value == value`, yield the item and continue the outer loop.
    - Else, if `self._validator(item_value)` is truthy, append the item to the cache for `item_value`.
    - Else, drop the item.
  - Items whose key fails the validator are never cached.
- `__contains__(self, value)`
  - If `self._validator(value)` is falsy, return False and do not touch the source. The docstring relies on this: `2 in s` on an infinite `count` returns False.
  - Otherwise, try `item = next(self[value])`.
    - On `StopIteration`, return False.
    - On success, push the item back onto the left side of the cache for `value` with `appendleft`, so the check consumes nothing. Then return True.
- `__iter__(self)`
  - Yields each distinct key, in order of first appearance.
  - First yield the keys that are already in the cache. Iterate over a snapshot such as `list(self._cache)`, because the cache may be mutated during iteration.
  - Then pull the remaining items from the source. For each item, compute its key. If the validator accepts the key, append the item to the cache for that key, and yield the key if it was not yielded before (track yielded keys in a set).
  - Nothing the source produced is lost: later `s[k]` calls still return all items for `k`.
- `__getitem__(self, value)`
  - If `self._validator(value)` is falsy, return an empty iterator, for example `iter(())`. Do not touch the source. The docstring shows `list(s[2])` returning `[]` for an infinite source.
  - Otherwise return `self._get_values(value)`.
- The docstring says that asking for a key with no items, when there is no validator, exhausts the source and caches everything. That falls out of `_get_values` naturally. Do not add special handling for it.

CONSTRAINTS:
- Keep the existing docstring exactly as it is. Its doctests must pass.
- Do not change the class name, `__all__`, `more.pyi`, or any other function in the repository.
- Do not add new imports or dependencies. Use what more.py already imports.
- Match the existing code style: 4-space indent, private attributes with a leading underscore, no type annotations in the `.py` file.
- Python 3 only. Do not use `print`.

TESTS:
- Run the existing tests: `python -m pytest tests/test_more.py -q`
- Run the doctests: `python -m pytest --doctest-modules more_itertools/more.py -q`
- Add a `BucketTests(TestCase)` class to `tests/test_more.py`, following the style of the other test classes there. Cover these cases:
  1. Basic behaviour, using the docstring example (`['a1','b1','c1','a2','b2','c2','b3']`, keyed by first character):
     - `sorted(list(s))` is `['a','b','c']`.
     - Consuming `s['a']` step by step gives `'a1'`, then `'a2'`, then `StopIteration`.
     - `list(s['b'])` is `['b1','b2','b3']`, and `list(s['c'])` is `['c1','c2']`.
  2. `in` checks:
     - `'a' in s` and `'b' in s` are True. `'z' in s` is False.
     - Checking `'a' in s` before reading `s['a']` must not consume anything: `list(s['a'])` still returns `['a1','a2']`.
  3. Order of keys: `list(bucket('abcabc', key=lambda x: x))` is `['a','b','c']`. Each key appears once.
  4. Iterating after partial use:
     - Read `next(s['b'])` first. Then `list(s)` must still list every key, with no duplicates.
     - Afterwards, each bucket must still return its remaining items.
  5. Validator with an infinite source, using `itertools.count(1, 2)` and key `x % 10`, with a validator that accepts only odd digits:
     - `2 in s` is False and `list(s[2])` is `[]`. Neither may hang.
     - `next(s[3])` is `3`, `next(s[5])` is `5`, and `list(islice(s[1], 3))` is `[1, 11, 21]`.
  6. Items rejected by the validator are not cached: with `range(10)`, key identity, and validator `lambda x: x < 5`, `list(s[3])` is `[3]` and `list(s[7])` is `[]`.
  7. Empty source: `list(bucket([], key=lambda x: x))` is `[]`, `0 in` the bucket is False, and `list(s[0])` is `[]`.
  8. Several child iterators for the same key share the cache: take `it1 = s['a']` and `it2 = s['a']`, then interleave `next` calls on them. Together they yield `'a1'` and `'a2'` exactly once each.
- Run `python -m pytest tests/test_more.py -q -k Bucket` to run only the new tests.

DONE WHEN:
- `bucket` no longer raises `NotImplementedError`, and every method in the stub (`__init__`, `__contains__`, `__iter__`, `__getitem__`) behaves as described above.
- All tests in `tests/test_more.py`, the new `BucketTests` included, pass.
- The doctests in `more_itertools/more.py` pass, the `bucket` doctests included.
- No file other than `more_itertools/more.py` and `tests/test_more.py` has changed.

REPORT:
- The list of files you changed.
- A short summary of the implementation: the methods and the private helper.
- The exact commands you ran, with their full final output:
  - `python -m pytest tests/test_more.py -q`
  - `python -m pytest --doctest-modules more_itertools/more.py -q`
  - `python -m pytest tests/test_more.py -q -k Bucket`
- Any spot where the docstring was ambiguous, and how you resolved it.