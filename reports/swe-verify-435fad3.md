## swe-verify — llm-serving-2x3070 main @ 435fad3 (base e45c10e), 2026-12-07, by Claude Fable 5.2 (ad-pc, session b4e95076)
Scope: `git diff --stat e45c10e..435fad3` → coderbench/make_tasks.py, coderbench/run.py, tests/test_coderbench.py, coderbench/tasks_hard.json, arms.json (data), results/coderbench/specs/h* (data).

| Layer | Verdict | Command | Evidence (pasted) |
|---|---|---|---|
| 1 Unit | PASS | `python -m pytest tests/test_coderbench.py -q -p no:cacheprovider`; `python -m pytest tests -q -p no:cacheprovider -m "not gpu"` | `17 passed in 7.83s`; `145 passed in 115.70s` |
| 1 Audit | PASS | `git diff e45c10e..435fad3 -- tests/` | additions only: 3 new tests (class stub, multi-edit task, no-lead spec); no existing assertion changed, no new skip, no mock of the code under test (the lead stand-in asserts it is never called) |
| 1 Red-green | PASS | scratch copy: `_pytest(ids, …)` → `_pytest(ids[:1], …)` (score only the first hidden class), run tests, discard copy | `FAILED test_multi_edit_task_needs_every_edit_undone`, `1 failed, 16 passed`; original: `17 passed` |
| 2 E2E | PASS | `python coderbench/make_tasks.py selfcheck <src>` (old set) and `… selfcheck <src> tasks_hard.json`; `run.py spec --taskfile tasks_hard.json --styles standard,tight,raw` | old set 8/8 ok; hard set 8/8 `base hidden=fail reference=PASS ok`; each of the two minmax bugs alone fails the hidden tests; 24 specs written, lead read nothing outside the task folder, no fenced code in any spec |
| 3 Perf | n/a | | no hot path |
| 4 Numerics | n/a | | no CUDA/Triton op |
| 5 Metrics | n/a | | harness does not change any model's outputs |
**Verdict: PASS** — the extended harness builds and scores multi-edit, class-stub and no-lead tasks at this commit, and the first task set still checks out. Gaps: no hard-set coder run had finished when this was written (board job coderbench-hard is running); the scoring timeout was cut from 300 s to 120 s and is only covered by the selfcheck, where the reference suite takes about 9 s.
