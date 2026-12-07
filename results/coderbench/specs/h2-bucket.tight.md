ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.

CONTEXT: `more_itertools/more.py` is a large module of iterator tools. The class `bucket` wraps an iterable and splits it into child iterators by a key function. It reads the source lazily and caches items that belong to other buckets until someone asks for them. Right now only the docstring and an `__init__` that raises `NotImplementedError` are there. This slice replaces that stub with a working class.

FILES: `more_itertools/more.py` is the only file to change. Change only class `bucket`, which is at lines 1138-1182 today. The docstring is lines 1139-1179 and the stub `__init__` is lines 1181-1182. Replace only lines 1181-1182 and leave the docstring exactly as it is.

READ ONLY:
- `more_itertools/more.py` lines 1138-1183 (the class and its docstring): Read with offset=1138, limit=46.
- `more_itertools/more.py` lines 6-7 (imports): Read with offset=6, limit=2. They show that `defaultdict` and `deque` are already imported.
- Always use Read with offset and limit. Never read the whole of `more_itertools/more.py`, because it is more than 5000 lines. Do not read the tests or any other file.

SIGNATURE:
- `class bucket:` (no base class, unchanged)
- `def __init__(self, iterable, key, validator=None):`
- `def __contains__(self, value):`
- `def _get_values(self, value):` (private helper; it is a generator)
- `def __getitem__(self, value):`
- `def __iter__(self):`

STEPS:
1. In `bucket`, delete the two lines `def __init__(self, *args, **kwargs):` and `raise NotImplementedError`. Keep the docstring.
2. Write `__init__(self, iterable, key, validator=None)`:
   - Set `self._it = iter(iterable)`.
   - Set `self._key = key`.
   - Set `self._cache = defaultdict(deque)`.
   - Set `self._validator = validator or (lambda x: True)`. This means that with no validator, every key is valid.
3. Write the generator method `_get_values(self, value)`. It yields, in order, every item of the source whose key equals `value`. Loop forever:
   a. If `self._cache[value]` is not empty, yield `self._cache[value].popleft()` and go back to the top of the loop.
   b. Otherwise, pull items from the source. Loop:
      - Call `item = next(self._it)`. If it raises `StopIteration`, `return` from the generator. Do not let `StopIteration` escape from inside a generator.
      - Compute `item_value = self._key(item)`.
      - If `item_value == value`, yield `item`. Then break out of this inner loop and go back to step a.
      - Else, if `self._validator(item_value)` is true, append `item` to `self._cache[item_value]`. Items whose key fails the validator are dropped.
4. Write `__getitem__(self, value)`:
   - If `self._validator(value)` is false, return `iter(())`, an empty iterator. Do not touch the source in this case.
   - Otherwise, return `self._get_values(value)`.
5. Write `__contains__(self, value)`:
   - If `self._validator(value)` is false, return `False`.
   - Otherwise, try `item = next(self[value])`. If that raises `StopIteration`, return `False`.
   - Otherwise, put the item back at the front of its cache with `self._cache[value].appendleft(item)`. This way a later `s[value]` still yields it first. Then return `True`.
6. Write `__iter__(self)`:
   - Consume all of `self._it` with a for loop. For each item, compute `item_value = self._key(item)`. If `self._validator(item_value)` is true, append the item to `self._cache[item_value]`.
   - Then `return iter(self._cache)`, an iterator over the keys. Use `return`, not `yield`, so that `__iter__` is a plain method and not a generator.

EXAMPLES:
- `s = bucket(['a1','b1','c1','a2','b2','c2','b3'], key=lambda x: x[0])`:
  - `sorted(list(s))` → `['a', 'b', 'c']`
  - `list(s['b'])` → `['b1', 'b2', 'b3']`
- `s = bucket(['a1','b1','a2'], key=lambda x: x[0])`:
  - `it = s['a']`; `next(it)` → `'a1'`; `next(it)` → `'a2'`; a third `next(it)` raises `StopIteration`.
- `s = bucket([1, 2, 3], key=lambda x: x)`:
  - `2 in s` → `True`, then `list(s[2])` → `[2]`. The item is not lost.
  - `5 in s` → `False`.
- Edge case with an infinite source and a validator: `s = bucket(itertools.count(1, 2), key=lambda x: x % 10, validator=lambda x: x in {1,3,5,7,9})`:
  - `2 in s` → `False`, and `list(s[2])` → `[]`. Both return immediately without looping forever.
- Empty source: `s = bucket([], key=lambda x: x)`:
  - `list(s['x'])` → `[]` and `list(s)` → `[]`.

CONSTRAINTS:
- Do not change the docstring, the class name, any other function, the imports, or `__all__`.
- Use only what is already imported: `defaultdict` and `deque` from `collections` (line 6). Add no imports and no dependencies.
- Code must be plain Python 3 and use 4-space indentation, matching the file.
- Do not create or edit test files.
- The only shell command you may run is the CHECK command below.

CHECK: `python -m pytest more_itertools/more.py --doctest-modules -q -k bucket`
Success means the last line reads `1 passed` (possibly followed by `, N deselected` and a time), with no failures or errors. If it says `0 selected` or `no tests ran`, check that the command was typed exactly as above.

DONE WHEN:
- The stub that raised `NotImplementedError` is gone.
- `bucket` has `__init__`, `_get_values`, `__getitem__`, `__contains__` and `__iter__`, each behaving as described in STEPS.
- All the EXAMPLES above hold.
- The CHECK command reports `1 passed` with no failures.
- Nothing outside class `bucket` in `more_itertools/more.py` was changed.

REPORT:
- Files changed (should be only `more_itertools/more.py`).
- The exact CHECK command you ran.
- The last line of its output.