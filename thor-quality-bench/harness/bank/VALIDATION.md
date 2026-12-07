# Task bank validation

Bank for the thor-qwen coding-agent benchmark: 9 bug-fix tasks (b01-b09) and 5 feature tasks (f01-f05) on the pinned more-itertools clone `harness/src/more-itertools` (commit 4aeb433, baseline **765 passed**). Task definitions: `tasks.json`. Hidden acceptance tests: `hidden/`. Reference implementations: `ref/`. Validation script: `validate.py` (raw results: `validation_results.json`, pytest outputs: `validation_logs/`, container wall times: `validation_containers.log`).

## Method

- Every test run used the benchmark's own container and command, as `run_task.in_box()` does: `docker run --rm --network none -u 1000:1000 -e HOME=/tmp -e PYTHONPATH=<repo> -v <repo>:<repo> -w <repo> --entrypoint python3 nvcr.io/nvidia/pytorch:26.03-py3 -m pytest -q -p no:cacheprovider ...` (Python 3.12.3, pytest 8.1.1). The only addition is `--name bankval-...`, so a run that timed out could be removed. Hidden tests were mounted read-only as `-v bank/hidden:/hidden:ro`, the way `check()` mounts the t3 test.
- Only one container ran at a time, because the soak benchmark and reflex were running. Every repo copy was a fresh `copytree` of the pinned clone (without `__pycache__`) under `bank/work/<id>`. These copies were deleted after validation. The pinned clone itself was not modified (`git status` is clean).
- **Bug task:** apply `old` -> `new` (asserted exactly one occurrence) -> full suite -> write the original file back -> full suite again. The task passes validation if the bugged suite has 1-6 failures, no errors, and failed + passed = 765 (collection is intact), and the reverted suite has 765 passed with 0 failed.
- **Feature task:** (a) hidden test with no implementation: it must fail. (b) append `ref/<id>.py` to `more_itertools/more.py` and add the name to `__all__`: the hidden test must pass, and the full suite must still have 765 passed with 0 failed.
- Pass/fail counts below come from the same summary-line parser as `run_task.counts()`.

## Bug tasks

| id | function | file | injected bug | bugged suite | failing tests | reverted suite | valid |
|---|---|---|---|---|---|---|---|
| b01 | `divide` | more.py | wrong comparison: `i <= r` -> `i < r` (remainder items go to one part too few) | 2 failed, 763 passed, 0 errors | `DivideTest::test_basic`<br>`DivideTest::test_large_n` | 765 passed, 0 failed | yes |
| b02 | `exactly_n` | more.py | off-by-one: `islice(iterator, n - 1, None)` -> `islice(iterator, n, None)` | 2 failed, 763 passed, 0 errors | `ExactlyNTests::test_false`<br>`ExactlyNTests::test_true` | 765 passed, 0 failed | yes |
| b03 | `constrained_batches` | more.py | wrong comparison: `> max_size` -> `>= max_size` (a batch that exactly fills max_size is split) | 2 failed, 763 passed, 0 errors | `ConstrainedBatchesTests::test_basic`<br>`ConstrainedBatchesTests::test_max_count` | 765 passed, 0 failed | yes |
| b04 | `windowed` | more.py | dropped branch: padding `(n - 1 if step >= n else step - 1)` -> `(step - 1)` (only wrong when step > n) | 1 failed, 764 passed, 0 errors | `WindowedTests::test_step` | 765 passed, 0 failed | yes |
| b05 | `chunked_even` | more.py | dropped conditional: `num_lists = q + (1 if r > 0 else 0)` -> `q + 1` | 2 failed, 763 passed, 0 errors | `ChunkedEvenTests::test_6`<br>`ChunkedEvenTests::test_evenness` | 765 passed, 0 failed | yes |
| b06 | `totient` | recipes.py | dropped dedupe: `for prime in set(factor(n))` -> `for prime in factor(n)` | 1 failed, 764 passed, 0 errors | `TotientTests::test_basic` | 765 passed, 0 failed | yes |
| b07 | `sieve` | recipes.py | off-by-one bound: `stop=isqrt(n) + 1` -> `stop=isqrt(n)` (p = isqrt(n) is never sieved) | 2 failed, 763 passed, 0 errors | `PrimeFunctionTests::test_primes`<br>`SieveTests::test_prime_counts` | 765 passed, 0 failed | yes |
| b08 | `polynomial_eval` | recipes.py | swapped arguments: `map(pow, repeat(x), ...)` -> `map(pow, ..., repeat(x))` | 1 failed, 764 passed, 0 errors | `PolynomialEvalTests::test_basic` | 765 passed, 0 failed | yes |
| b09 | `running_min` | recipes.py | wrong comparison: `value < s[-1][1]` -> `value > s[-1][1]` (the running_max test) | 2 failed, 763 passed, 0 errors | `TestRunningMin::test_maxlen`<br>`TestRunningStats::test_single_example` | 765 passed, 0 failed | yes |

Failing test ids are relative to the test file. Full node ids are in `tasks.json` (`failing_tests`). b01-b05, b09: tests/test_more.py. b06-b08: tests/test_recipes.py.

## Feature tasks

| id | function | hidden-test assertions | (a) hidden, no implementation | (b) hidden, with reference | (b) full suite, with reference | valid |
|---|---|---|---|---|---|---|
| f01 | `drop_last` | 10 | 4 failed, 0 passed (rc 1) | 4 passed, 0 failed (rc 0) | 765 passed, 0 failed | yes |
| f02 | `run_spans` | 8 | 2 failed, 0 passed (rc 1) | 2 passed, 0 failed (rc 0) | 765 passed, 0 failed | yes |
| f03 | `merge_intervals` | 10 | 3 failed, 0 passed (rc 1) | 3 passed, 0 failed (rc 0) | 765 passed, 0 failed | yes |
| f04 | `peaks` | 10 | 3 failed, 0 passed (rc 1) | 3 passed, 0 failed (rc 0) | 765 passed, 0 failed | yes |
| f05 | `nth_occurrence` | 10 | 3 failed, 0 passed (rc 1) | 3 passed, 0 failed (rc 0) | 765 passed, 0 failed | yes |

None of the five names existed anywhere in the pinned repo (`more_itertools/`, `tests/`, `docs/`, `README.rst`) before validation. Each hidden test also asserts the name is in `more_itertools.more.__all__`, as the t3 test does.

## Container time

- Formal validation (`validate.py`): 33 container runs, 560 s (9.3 min).
- All bank containers, including the baseline run, the bug-candidate screen, the symptom capture and the reference doctest check: **1091 s (18.2 min)**. The per-run list is in `validation_containers.log`.

## Caveats for wiring the bank into run_task.py

1. `check()` is written for t2/t3 only. For bank bug tasks, the allowed changed file must be the task's `file`: b06-b09 live in `more_itertools/recipes.py`, but t2's rule only allows `more_itertools/more.py`. For feature tasks, the hidden-test path must be `/hidden/test_<id>_hidden.py` (mount `bank/hidden` at `/hidden:ro`), and `test_added` must look for the task's `function`, not `longest_run`. The suite baseline stays 765 for every task (feature runs need `passed > 765`, as in t3).
2. b09's failing tests (`TestRunningMin::test_maxlen`, `TestRunningStats::test_single_example`) are in tests/test_more.py, but `running_min` lives in recipes.py. This is deliberate and the prompt is accurate, but the agent has to search for the function.
3. The test counts in the prompts are pytest test functions. A test with several failing `subTest`s counts once, e.g. b06 breaks four `subTest` cases of `TotientTests::test_basic` (n = 4, 9, 12, 6**20: every n with a repeated prime factor), but the prompt says one test. b04 breaks only the `n=3, step=7` case of `WindowedTests::test_step`, because the dropped branch matters only when step > n and the extra padding is long enough to complete another window. Both were checked by running the bugged function on every case.
4. pytest does not run the doctests: `load_tests()` in the test files is a unittest hook. An agent that runs `python -m unittest` will also see one failing doctest for 7 of the 9 bugs. Checked on the bugged copies: divide, exactly_n, constrained_batches, totient, sieve, polynomial_eval and running_min fail one doctest each. The windowed and chunked_even doctests still pass. This does not affect the pytest-based pass rule.
5. Hang/OOM risk in the features: f01 and f04 ask for laziness. The hidden tests check this with *finite* generators that raise `AssertionError` if read too far, so a non-lazy solution fails instead of hanging. The prompts give no infinite-iterator example. Still, an agent's own test could call `itertools.count()` on a non-lazy implementation. That would hang the suite in `check()` until `in_box()`'s 900 s timeout, with memory growing all the time, because `in_box` sets no `--memory` limit. `subprocess.TimeoutExpired` is not caught, and killing the `docker run` client does not stop the container. Suggestion: add `--memory`/`--pids-limit` and `--name` to `in_box`, and on a timeout run `docker rm -f` on that container. The same risk already exists for t3.
6. A bug can be fixed in more than one way. The pass rule is the suite (765 passed) plus the changed-file rule, not an exact revert. For b05 (chunked_even) and b04 (windowed), a different but correct fix is possible.
7. f05's signature uses `_marker`. That is the sentinel more.py imports from recipes.py, and the prompt says so. The hidden test only passes `default` by keyword.
8. f03 returns a list (the prompt says so), and the hidden test compares with `assertEqual` against lists of tuples. A solution that returns lists of lists, or an iterator, fails. This is intended: the spec says "returns a new list of `(start, end)` tuples".

## Appendix: bug candidates screened but not used

All 20 candidates were screened first, in one sequential container run (full suite per candidate). These were not formally validated and are not in `tasks.json`. They are kept as spares, all with 1-5 failures and no errors:

| function | file | old -> new | screen result |
|---|---|---|---|
| `difference` | more.py | `return chain(first, map(func, b, a))` -> `return chain(first, map(func, a, b))` | 2 failed, 763 passed: DifferenceTest::test_normal, DifferenceTest::test_roundtrip |
| `rstrip` | more.py | drop the `cache_clear()` line after `yield from cache` | 2 failed, 763 passed: StripFunctionTests::test_hashable, StripFunctionTests::test_math |
| `adjacent` | more.py | `adjacent_to_selected = map(any, windowed(selected, 2 * distance + 1))` -> `adjacent_to_selected = map(any, windowed(selected, 2 * distance))` | 5 failed, 760 passed: AdjacentTests::test_consecutive_true, AdjacentTests::test_distance, AdjacentTests::test_grouping, AdjacentTests::test_typical, AdjacentTests::test_zero_distance |
| `zip_offset` | more.py | `staggered.append(chain(repeat(fillvalue, -n), it))` -> `staggered.append(chain(repeat(fillvalue, n), it))` | 5 failed, 760 passed: StaggerTest::test_default, StaggerTest::test_longest, StaggerTest::test_offsets, ZipOffsetTest::test_longest, ZipOffsetTest::test_shortest |
| `padded` | more.py | `yield islice(iterator_with_repeat, n - 1)` -> `yield islice(iterator_with_repeat, n)` | 1 failed, 764 passed: PaddedTest::test_next_multiple |
| `polynomial_derivative` | recipes.py | `powers = reversed(range(1, n))` -> `powers = reversed(range(n))` | 1 failed, 764 passed: PolynomialDerivativeTests::test_basic |
| `running_mean` | recipes.py | `if len(window) > n:` -> `if len(window) >= n:` (in `_windowed_running_mean`) | 2 failed, 763 passed: TestRunningStats::test_single_example, RunningMeanTests::test_maxlen |
| `nth_combination` | recipes.py | `while index >= c:` -> `while index > c:` | 2 failed, 763 passed: NthCombinationTests::test_basic, NthCombinationTests::test_long |
| `subslices` | recipes.py | `slices = starmap(slice, combinations(range(len(seq) + 1), 2))` -> `slices = starmap(slice, combinations(range(len(seq)), 2))` | 1 failed, 764 passed: SubslicesTests::test_basic |
| `multinomial` | recipes.py | `return prod(map(comb, accumulate(counts), counts))` -> `return prod(map(comb, counts, accumulate(counts)))` | 1 failed, 764 passed: MultinomialTests::test_basic |
| `tail` | recipes.py | `return islice(iterable, max(0, size - n), None)` -> `return islice(iterable, size - n, None)` | 1 failed, 764 passed: TailTests::test_sized_less |
