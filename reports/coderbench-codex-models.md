# Which ChatGPT-side model for the Codex worker (2026-12-15 and 2026-12-16, on the PC `3070`)

Question from earth: gpt-6.3-astra is expensive; is a smaller model as good as Sonnet for the worker's job?

## Set-up
- Hard set: 8 tasks from more-itertools, 2 repeats each (`coderbench/tasks_hard.json`). Same hidden tests and scoring for every arm.
- Style "raw": the coder gets the task statement, no spec from the lead. A failed try gets a correction from the lead (Opus), at most 2.
- Codex 0.177.4, headless, in a container that sees only the task's folder. Model and reasoning effort are given explicitly.
- Sonnet ran in Claude Code (arm H2, 2026-12-07).

## Result
| Arm | Model, effort | Runs | Passed first try | Passed in the end | Lead's corrections | Coder time, total | Median per task | Runs that touched a file outside the task | Tokens (Codex's own count) |
|---|---|---|---|---|---|---|---|---|---|
| H2 | Sonnet, Claude Code | 16 | 10 | 16 | 6 | 17.7 min | 50 s | 1 | not comparable |
| H9 | gpt-6.3-astra, high | 14 | 10 | 14 | 4 | 47.9 min | 142 s | 3 | 322,750 |
| H10 | **gpt-6.2-sol, medium** | 16 | **12** | **16** | 5 | 45.8 min | 121 s | 1 | 394,733 |
| H11 | gpt-6-luna, medium | 16 | 3 | 13 | 20 | 42.7 min | 161 s | 2 | 321,102 |
| H8 | gpt-6.3-astra, high, in Freehand | 16 | 12 | 16 | 6 | 59.8 min | 138 s | 0 | not printed |

Per task (P = passed first try, p = passed after a correction, F = failed; the digit is the number of corrections; two repeats):

| Task | Sonnet | astra high | sol medium | luna medium |
|---|---|---|---|---|
| h1-seekable | P0 P0 | P0 P0 | P0 P0 | p1 p1 |
| h2-bucket | p1 p1 | P0 P0 | P0 P0 | p2 F2 |
| h3-distinct-permutations | P0 P0 | P0 P0 | P0 P0 | P0 p1 |
| h4-islice-extended | p1 p1 | p1 p1 | p1 p2 | p2 F2 |
| h5-numeric-range | p1 p1 | p1 p1 | p1 p1 | F2 p2 |
| h6-replace-crossfile | P0 P0 | P0 P0 | P0 P0 | p2 p1 |
| h7-minmax-two-bugs | P0 P0 | P0 (one run) | P0 P0 | p1 p1 |
| h8-islice-helper | P0 P0 | P0 (one run) | P0 P0 | P0 P0 |

## Reading
- **gpt-6.2-sol at medium is in the same class as Sonnet and astra here:** every task passed in the end, 12 of 16 on the first try (Sonnet 10 of 16, astra 10 of 14). With 16 runs an arm, a difference of 2 is noise; the three are not told apart by this test.
- **gpt-6-luna is not:** 3 of 16 on the first try, 3 runs never passed, and it needed 20 corrections from the lead against 5. Its low price is paid back by the lead (Opus): $2.15 of corrections against $0.74.
- **astra in Codex against astra in Freehand:** on the 14 runs both have, 10 of 14 on the first try each, and all passed in the end. The harness made no difference to the outcome.
- **Speed:** every Codex arm takes about 2 to 3 times as long per task as Sonnet in Claude Code.
- **Price:** OpenAI's rate card (learn.chatgpt.com/docs/pricing, read 2026-12-16) charges gpt-6.2-sol a quarter of gpt-6.3-astra per token (50 / 2.5 / 250 credits per million input / cached input / output tokens against 200 / 10 / 1,000); gpt-6-luna is 2.5 / 0.25 / 12.5. Tokens per run were about the same (sol 24.7k, astra 23.1k), so a task on sol costs roughly a quarter of one on astra. This is an estimate: Codex prints one token total per session, not the split into input, cached and output, and the plan's own usage page was not read.

## Limits of this test
- 16 runs an arm, one repository (more-itertools), Python only.
- astra ran at effort high and the two smaller models at medium; sol was not tried at high, astra not at medium.
- h4 and h5 failed on the first try in every arm, for every model: the task statement alone does not hold what their hidden tests ask. They add no information about which model is better.
- The last two astra runs of 2026-12-15 hit the ChatGPT plan's usage limit; they are kept apart in `results/coderbench/invalid-usage-limit/` and not counted. `run.py` now stops at such a failure and records nothing.

## Decision it supports
Pin the Codex worker to gpt-6.2-sol at medium effort. Do not use gpt-6-luna for coding steps.
