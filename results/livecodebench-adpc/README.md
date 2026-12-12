# LiveCodeBench v6 on ad-pc (2 × RTX 3070 8 GB)

Run 2026-12-09 to 2026-12-12 (+07). No PC reset. Per-problem records: `problems.json`.

## What was run
- **Problems:** the 175 that `release_v6` adds to `release_v5` (contest dates 2025-01 to 2025-04; 63 LeetCode, 112 AtCoder).
- **Prompt, code extraction, scorer:** LiveCodeBench's own (repo commit 28fef95, `OpenAIChat` prompt style,
  `custom_evaluator`, 6 s per test). Only the client that calls the local server is ours.
- **Server:** llama.cpp 4066b9d, context 65,536, one request at a time.
- **Sampling:** the model cards' thinking-mode settings (temperature 1.0, top_p 0.95, top_k 20), thinking on at each
  model's default effort, one sample per problem, at most 60,000 output tokens (thinking included).

## Results
| Model file | Passed | Easy | Medium | Hard | Cut off at 60,000 tokens | Passed among finished | Median time | Generation time |
|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B UD-Q3_K_XL | 127/175 (72.6 %) | 43/43 | 44/52 | 40/80 | 35 | 127/140 (90.7 %) | 632 s | 48.9 h |
| Qwen4-35B-A3B Q4_K_M | 110/175 (62.9 %) | 40/43 | 40/52 | 30/80 | 35 | 110/140 (78.6 %) | 145 s | 30.3 h |

99 problems were solved by both, 28 only by the 27B, 11 only by Qwen4.

A cut-off problem spent all 60,000 tokens before giving an answer and counts as a failure. The 60,000 limit is
this machine's (65,536 context); the model cards allow up to 262,144 thinking tokens.

## Published number
Qwen's card gives LiveCodeBench v6 = 90.3 for Qwen3.8-27B. It does not state the problem set, the sampling
settings or the thinking budget, so the two numbers are not the same measurement. There is no published
LiveCodeBench number for Qwen4-35B-A3B.

## Limits
- One sample per problem. With 175 problems the 95 % interval is about ±7 points.
- "Passed among finished" leaves out the cut-off problems, which are mostly hard ones; it is not a score.
- Three 27B problems were first cut off at an earlier 32,768 limit and re-run at 60,000; only the re-runs count.
