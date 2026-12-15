# DeepSWE 1.1 on ad-pc: Qwen4-35B-A3B, partial run (stopped)

**Status: stopped on 2026-12-15 by earth after 7 graded tasks of a planned 30.** The local model is set aside as a
coding worker on this PC, so the run was not finished and the Qwen3.8-27B run was cancelled.

## Result
| | Graded | Passed | Failed | Notes |
|---|---|---|---|---|
| Up to 9 hours per task (our setting) | 7 | 2 | 5 | none timed out |
| Counting only tasks finished within the official 3 hours | 7 | 1 | 6 | `numba-stencil-boundary-modes` passed after 3 h 0 min 39 s |

Published figure for this model: 61.8 on all 113 tasks (harness not stated). Seven tasks is far too few for a
comparison; the interval on 2 of 7 runs from about 8 % to 65 %.

| Task | Result | New tests passed | Old tests passed | Agent time |
|---|---|---|---|---|
| pebble-durability-wait-apis | pass | 59 / 59 | 44 / 44 | 1 h 48 min |
| numba-stencil-boundary-modes | pass | 29 / 29 | 827 / 827 | 3 h 01 min |
| kombu-single-active-consumer-priority | fail | 83 / 85 | 1421 / 1421 | 1 h 14 min |
| koota-pair-relation-tracking | fail | 36 / 38 | 172 / 172 | 4 h 59 min |
| textual-kitty-key-phases | fail | 21 / 23 | 57 / 57 | 1 h 45 min |
| koota-query-predicates | fail | 0 / 43 | 172 / 172 | 2 h 55 min |
| vulture-persistent-analysis-cache | fail | 0 / 24 | 295 / 295 | 1 h 36 min |
| tengo-destructuring-bindings | cancelled at the stop | | | 2 h 18 min so far |

A task passes only when every new test and every old test passes. Three of the five failures missed by two new tests.
The two 0-of-N failures were not examined.

Smoke test before the run (official 3-hour limit, `koota-query-predicates`): the agent was still editing at the limit.
The grader only sees committed work, so the unfinished work scored 0 of 43.

## Setup
- Model: Qwen4-35B-A3B Q4_K_M on llama.cpp 4066b9d, 2 x RTX 3070 8 GB, 131,072-token window, thinking on (default).
- Harness: Claude Code inside Pier 0.3.1's Docker sandbox, one task at a time, tasks sampled with `--n-tasks 30 --sample-seed 0`.
- Changed from the official setup: agent time limit 9 hours instead of 3 (`--agent-timeout-multiplier 3`);
  context compaction at 120,000 tokens; 32,768 output tokens per response.
- Per-task records: `tasks.json` (includes the smoke test). The PC did not reset during the run.
