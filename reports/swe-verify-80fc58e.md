## swe-verify — llm-serving-2x3070 main @ 80fc58e (base effb06d), 2026-12-07, by Claude Fable 5.2 (ad-pc, session b4e95076)
Scope: `git diff --stat effb06d..80fc58e` → coderbench/make_tasks.py, coderbench/run.py, coderbench/report.py (new), tests/test_coderbench.py (new), coderbench/*.json, briefs (data), results/coderbench/ (data).

| Layer | Verdict | Command | Evidence (pasted) |
|---|---|---|---|
| 1 Unit | PASS | `python -m pytest tests/test_coderbench.py -q -p no:cacheprovider`; `python -m pytest tests -q -p no:cacheprovider -m "not gpu"` | `14 passed in 9.72s`; `142 passed in 125.61s` |
| 1 Audit | PASS | `git diff effb06d..80fc58e -- tests/` | one new file, additions only; no existing test touched; one skip, only where `systemd-run` is absent (the cap is a no-op there by design); the fake stands in for the remote model call, never for the scorer or the run loop under test; expected values written by hand (Wilson 8/16 = 0.280-0.720) |
| 1 Red-green | PASS | (a) scratch copy, `"passed": hidden and full` → `hidden or full`, run tests, discard copy; (b) add a stream event whose `message` is a string before fixing `parse_stream` | (a) `FAILED test_score_fails_when_the_fix_breaks_another_function`, `1 failed, 13 passed`; original: `14 passed` (b) `FAILED test_parse_stream_counts_tools_errors_and_outside_reads` before the fix, `13 passed` after |
| 2 E2E | PASS | `python coderbench/make_tasks.py selfcheck <more-itertools v11.2.1>`; `python coderbench/run.py spec`; board job `coderbench-all` / `coderbench-all2` | selfcheck: 8/8 `base hidden=fail reference=PASS ok`; 16 specs written, no reads outside the task folder; 48 runs finished with valid JSON (Opus 16/16, Sonnet 16/16, Qwen4 tight 16/16); resume: the restarted job skipped the 32 finished cloud runs; a real 61 GB runaway test (out-of-memory kill, 11:34) led to the memory cap, now covered by a unit test |
| 3 Perf | n/a | | no hot path; wall times are the measurement, not a claim about the harness |
| 4 Numerics | n/a | | no CUDA/Triton op |
| 5 Metrics | n/a | | harness does not change any model's outputs |
**Verdict: PASS** — the harness builds tasks, scores with hidden tests, runs the correction loop and resumes, on ad-pc at this commit. Gaps: the correction loop has only run against the fake coder (no real run has failed yet); the 40-minute session timeout path and the Qwen3.8-27B arm are not yet exercised; the red-green for (a) was done on a scratch copy because a board job was importing the live file.
