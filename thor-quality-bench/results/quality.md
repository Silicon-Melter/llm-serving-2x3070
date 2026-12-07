# Quality: pass rates on 16 tasks x 3 (ROADMAP 6F, PLAN.md amendments 20, 20b, 21)

**Status:**
- Arm B_on (Qwen4-35B-A3B, thinking on) done, 48/48.
- Claude baseline S_on (Sonnet 5.5) done, 48/48.
- Arms B_off, A_on and A_off are deferred to the evening of 2026-12-07 (earth: "stop at Model B, thinking on"; the Thor
  is powered off for RETINA work). This file gets their rows when they run.

## Conditions
- **Shared by all arms:**
  - Tasks: t2, t3 and the 14 validated bank tasks (harness/bank), 10 bug fixes and 6 new functions with hidden tests.
    Each task 3 times, in the same seeded shuffled order.
  - 4 sessions at once, 30-min cap, no Claude lead (one session per task).
  - Claude Code 2.1.337 with the same flags, tools (Read, Edit, Write, Grep, Glob, Bash), allowlist (pytest, git
    diff/status, ls), 8,192 output cap and `effortLevel: high`.
  - The same checks, run in a no-network container.
  - 120 W mode; reflex and retina-observe running.
- **Pass rules (amendment 20b):**
  - Strict pass: repo checks pass (suite green, only the right files changed, hidden test passes for new functions, a
    test added) AND the session ended by itself within 30 min.
  - Code pass: repo checks pass, timeouts included.
  - Intervals are Wilson 95%.
- **B_on:** Qwen4-35B-A3B Q4_K_M on llama.cpp 4066b9d (`-np 16 -c 524288 --kv-unified -fa on`), thinking on.
  - Sessions run in the no-GPU worker container.
  - 2026-12-07 10:26-13:45. Power mean 53.9 W (GPU 26.6 W), tj max 63.4 C.
- **S_on, Claude baseline (amendment 21; earth: "add the baseline but run it now"):** Claude Sonnet 5.5 via the
  Anthropic API, under earth's Claude Code login.
  - Sessions run on the host, because the API needs the login. Isolation is by permission rules: user settings, hooks
    and plugins not loaded; reads of hidden tests, references, other runs and study notes denied.
  - Tests the session runs itself use the host's Python (the suite passes there: 765). Everything else is as for B_on.
  - 2026-12-07 13:53-14:09. No GPU use.
  - Contamination audit: 0 tool calls touched any denied or suspect path.
  - Cost reported by Claude Code: 3.31 USD in total, 0.02-0.17 per run.
- **cam1 outage 12:03:43-14:05:24** (the Pi went off the network): reflex had no frames to process.
  - 26 B_on runs and 41 S_on runs overlap it.
  - Reflex was never slowed by either arm. The low lines are the outage edges: 3.6 fps at 12:03:48 and 0.0 fps at
    14:05:29.

## Result
| arm | runs | strict pass | code pass | bug fixes, strict | new functions, strict | timeouts | wall median (range) |
|---|---|---|---|---|---|---|---|
| B_on: Qwen4-35B-A3B, thinking on | 48 | **34/48 = 71% (57-82)** | 41/48 = 85% (73-93) | 26/30 = 87% (70-95) | 8/18 = 44% (25-66) | 13 | 816 s (110-1803) |
| **S_on: Claude Sonnet 5.5 (baseline)** | 48 | **48/48 = 100% (93-100)** | 48/48 = 100% (93-100) | 30/30 = 100% (89-100) | 18/18 = 100% (82-100) | 0 | 34 s (9-105) |
| B_off | | evening | | | | | |
| A_on | | evening | | | | | |
| A_off | | evening | | | | | |

**Per session:**

| arm, task type | wait when passing: median (range) | output tokens, median | requests, median |
|---|---|---|---|
| B_on, bug fix | 236 s (110-933) | 4,636 | 10 |
| B_on, new function | 1,351 s (769-1,744) | 30,092 | 42 |
| S_on, bug fix | 32 s (9-43) | 992 | 3 |
| S_on, new function | 68 s (45-105) | 6,109 | 9 |

**Per task, strict passes of 3** (code passes in brackets):

| bug fix | t2 | b01 | b02 | b03 | b04 | b05 | b06 | b07 | b08 | b09 |
|---|---|---|---|---|---|---|---|---|---|---|
| B_on | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 1 (2) | 3 (3) | 1 (1) | 3 (3) | 3 (3) |
| S_on | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) |

| new function | t3 | f01 | f02 | f03 | f04 | f05 |
|---|---|---|---|---|---|---|
| B_on | 3 (3) | 1 (2) | 1 (2) | 2 (2) | 0 (3) | 1 (2) |
| S_on | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) | 3 (3) |

## What fails (B_on)
14 of 48 runs failed the strict rule:
- **13 timeouts.**
- **1 error ending (b05 r1):** a reply passed the 8,192-token output cap while thinking.

The timeouts are long thinking, not slow serving:

| B_on sessions | n | wall | output tokens | thinking (chars) | requests | `python -c` / doctest denials |
|---|---|---|---|---|---|---|
| strict pass | 34 | median 304 s | median 5,116 (1,379-30,993) | median 12,774 | median 10 | median 3 (1-10) |
| timeout | 13 | 1,803 s | median 32,902 (25,475-43,941) | median 95,671 (66k-115k) | median 38 (7-66) | median 8 (2-13) |

- **7 of the 13 timeouts had correct code at the cap.** The session kept verifying and re-thinking. f04 was correct in all
  3 runs, and all 3 hit the cap.
- **The other 6 left wrong or incomplete code:**
  - b07 `sieve` twice;
  - f01, f02 and f03 once each;
  - f05 once with no test added.
- **Denials go with timeouts:** timed-out sessions were refused `python -c` / doctest about 3x as often as passing ones.
- **The outage did not change the outcome:** 19 of 26 overlapping B_on runs passed strict, against 15 of 22 before it.

## Against the expectations (written before each run)
- **B on, "80-95%" (amendment 20):**
  - Strict: NOT met. 71% (57-82).
  - Code-only: met. 85% (73-93).
- **B on, "a few output-cap failures":** met. One.
- **Sonnet (amendment 21):**
  - "Strict 85-100%, bug fixes 90-100%, new functions 80-100%": met. 100% on every count.
  - "0-2 timeouts": met. 0.
  - "Wall median 2-5 min for a bug fix, 4-10 min for a new function": NOT met. It was much faster: 32 s and 68 s.
- **The pre-registered reading (amendment 21):** Sonnet's new-function rate is 80% or more (18/18), so **model B's gap
  on new functions is Qwen's, not the harness's or the cap's.** The same allowlist, cap and checks let Sonnet pass every
  task in about a minute.

## Reading
- **The tasks and the harness are fair.** A frontier model passes all 48 with the same tools, the same allowlist and
  the same cap, with zero timeouts and about one denial per run.
- **Qwen4-35B-A3B on the Thor:**
  - matches Claude on most bug fixes (8 of 10 tasks 3/3), at ~7x the wait (4 min vs 32 s at 4 users);
  - falls well short on new functions with tests (44% vs 100% strict). It usually gets the code right (85% code-only
    overall) but does not stop.
- **Speed is not a hardware comparison.** Sonnet runs on Anthropic's datacenter; the numbers show the experience a
  user gets, not what the Thor could do with a stronger model.
- **What the local setup buys:** no data leaves the machine, no per-use cost (Sonnet cost 0.07 USD per task on average here), and
  it works offline.
- **Two untested setup changes could narrow the new-function gap; they are earth's decision:**
  - allow `python -c` in the worker allowlist;
  - a server-side thinking budget below 8,192 tokens.

Data:
- harness/runs/hF_B_on_*, harness/runs/sF_S_on_*.
- results/quality_data.json (per run). `python3 -I harness/quality_analyse.py` reproduces every table, the
  contamination audit and the cost.
- Watch and power logs: raw/hF_B_on.*, raw/sF_S_on.* (sF_S_on: power mean 19.6 W, GPU 2.7 W).
