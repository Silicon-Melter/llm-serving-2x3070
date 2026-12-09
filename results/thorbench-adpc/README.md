# Thor's quality benchmark, run on ad-pc (2 × RTX 3070 8 GB)

Run 2026-12-08 09:43 to 2026-12-09 07:44 (+07). No PC reset during the runs. Per-run records: `runs.json`.

## What was run
The benchmark is the one the Thor session wrote (branch `thor-quality-bench`, commit f943438): 16 tasks on
more-itertools (10 bug fixes, 6 new functions with tests) × 3 repeats, shuffled with seed 20261207, no lead,
30-minute cap per run. The worker is headless Claude Code 2.1.337 in a Docker container pointed at the local
llama-server (llama.cpp 4066b9d). Checks run in a container with no network.

- **Strict pass:** the checks pass and the session ended by itself inside the cap.
- **Code pass:** the checks pass, including runs that hit the cap.

Changes for ad-pc: image `python:3.12-slim` + git + pytest 8.1.1 (Thor used an NGC PyTorch image), port 8090,
and a 6 GiB memory limit on the worker and check containers (added after the first 27 runs of the Qwen4
thinking-on arm).

| Arm | Model file | Context | Sessions at once | Thinking |
|---|---|---|---|---|
| A_on / A_off | Qwen3.8-27B UD-Q3_K_XL | 65,536, q8 KV cache | 1 | on / off (`--reasoning-budget 0`) |
| B_on / B_off | Qwen4-35B-A3B Q4_K_M | 262,144 shared by 4 slots | 4 | on / off |

## Results (48 runs per arm)
| Arm | Strict pass | Code pass | Bug fixes strict | New functions strict | Timeouts | Stopped by itself with failing checks | Median wall (range) |
|---|---|---|---|---|---|---|---|
| A_on: 27B, thinking on, 1 at a time | 43/48 | 44/48 | 28/30 | 15/18 | 3 | 2 | 650 s (64–1,803) |
| A_off: 27B, thinking off, 1 at a time | 41/48 | 41/48 | 26/30 | 15/18 | 0 | 7 | 251 s (38–1,525) |
| B_off: Qwen4, thinking off, 4 at a time | 31/48 | 35/48 | 30/30 | 1/18 | 17 | 0 | 459 s (167–1,803) |
| B_on: Qwen4, thinking on, 4 at a time | 25/48 | 27/48 | 23/30 | 2/18 | 23 | 0 | 1,656 s (263–1,803) |

Both gates passed for every arm.

## Reading the table
- **The two models were not run the same way.** The 27B ran one session at a time because its 64k window
  cannot be shared. Qwen4 ran four at once, as on Thor, and each session then gets about a quarter of the
  machine's roughly 25 tokens/s. This table does not rank the models.
- **Qwen4, four at once:** every failure is a timeout. No run ended by itself with failing checks.
  New-function tasks almost never fit the 30-minute cap at that speed (3 of 36).
- **27B, one at a time:** new-function tasks fit the cap (30 of 36).
- **27B with thinking off** ended 7 runs by itself with failing checks (b02, b05, b06, b08, f01, f02, f05).
  With thinking on there were 2 (b04, where the session errored after 10 turns, and f03).
- One A_on run (f02, repeat 1) ended with a session error but its checks pass; the harness counts it as a
  strict pass and so does this table.

## Thor's numbers for the same benchmark (from the Thor session, 48 runs per arm)
| Arm | Strict | Code | Bug fixes | New functions | Timeouts | Median |
|---|---|---|---|---|---|---|
| Sonnet 5.5 | 48/48 | 48/48 | 30/30 | 18/18 | 0 | 34 s |
| 27B FP8 on vLLM, thinking off | 40/48 | 42/48 | 25/30 | 15/18 | 5 | 572 s |
| Qwen4, thinking off | 38/48 | 41/48 | 29/30 | 9/18 | 5 | 208 s |
| Qwen4, thinking on | 34/48 | 41/48 | 26/30 | 8/18 | 13 | 816 s |
| 27B, thinking on | 28/48 | 38/48 | 25/30 | 3/18 | 19 | 1,304 s |

Thor ran every arm four sessions at a time.

## Not done
- Qwen4 one session at a time on ad-pc, which is what a model comparison here needs.
- The ported harness is on ad-pc at `/media/earth/SSD2/llm-serving/thor-quality-bench/`; it is not in this repo.
