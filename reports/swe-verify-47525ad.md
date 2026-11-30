## swe-verify — llm-serving-2x3070 main @ 47525ad (base fce0835 = origin/main), 2026-11-30, by Claude (ad-pc, session b4e95076)
Scope: `git diff --stat fce0835..47525ad -- scripts tests`, 4 commits, 363 insertions, 18 deletions.
- **scripts/06_quality.sh:** a config named `sgl-*` is served by SGLang (04's JIT environment and failure reason); Stage A is told the engine and the port; new row `sgl-8b-w8a8_tp2_fp8kv_nopg`.
- **scripts/07_kld.py:** `collect --engine sglang` reads prompt log-probabilities from SGLang's `/generate`.
- **scripts/09_roofline.py:** `kv_bytes` (FP8 KV = 1 byte per value) in the ceiling; `*_fp8kv*` configs use it.
- **scripts/12_frontier_share.py:** our tuned points and llama.cpp runs against the 3070's ceiling, read from raw results.
- **Tests:** tests/test_scripts.py, test_kld.py, test_roofline.py, test_frontier_share.py.
- **Data:** results/quality/m4-18e63e5/sgl-8b-w8a8_tp2_fp8kv_nopg, results/frontier_share.csv.

| Layer | Verdict | Command | Evidence (pasted) |
|---|---|---|---|
| 1 Unit | PASS | `env -u LD_LIBRARY_PATH python3 -m pytest tests -q` at 47525ad | `93 passed in 54.60s`, 0 skipped |
| 1 Audit | PASS | `git diff --numstat fce0835..47525ad -- tests/` | `43 0 test_frontier_share.py`, `68 0 test_kld.py`, `21 0 test_roofline.py`, `108 0 test_scripts.py`: **additions only, no line removed.** No skip or xfail except one skip that fires only when the SGLang env is missing (it ran here). **Fakes stand in only for external programs:** the SGLang python and vllm (serve `/health`, log their arguments), the Stage A client binary, nvidia-smi, and a local HTTP server that answers in each engine's reply format. The real 06 loop and the real `collect` run. Expected values are written by hand, not pasted from output, except `test_every_listed_point_exists_in_the_committed_results`, which checks only that the files exist and shares are in (0, 1). |
| 1 Red-green | PASS | One mutation at a time in a detached worktree; run the module's tests; restore (`scratchpad/mutate.py`, then 5 by hand) | **27 of 27 caught.** **07:** position 0 kept / no token-id check / not sorted / top-K not cut / engines swapped / temperature 0 / `logprob_start_len` −1 / default engine sglang → `FAILED test_sglang_rows_…` or `test_collect_asks_each_engine_its_own_endpoint_and_gets_the_same_rows`. **06:** sgl row started as vllm / collect not told engine and port / collect always vllm / 64 running requests / no JIT env / vLLM flags to SGLang → `FAILED test_quality_starts_sglang_for_sgl_configs_and_collects_from_it`; row drops `--disable-prefill-cuda-graph` / ambiguous `--cuda-graph-max-bs` → `FAILED test_quality_sglang_flags_exist_in_the_installed_sglang`; old server-summary pattern → `FAILED test_quality_starts_sglang_…`. **09:** `kv_bytes` ignored / table ignores FP8 KV / `kv_bytes_of` always 2 → `FAILED test_fp8_kv_halves_the_kv_bytes` or `test_table_gives_fp8_kv_configs_their_own_ceiling`. **12:** prompt row taken / first repeat only / prompt length ignored / FP8-KV ceiling not used / cards ignored / other loads pooled → `FAILED test_our_tuned_points_are_read_from_the_raw_results`; missing result not an error → `FAILED test_a_listed_result_that_is_missing_is_an_error`. Restored: worktree clean, `92 passed` (93 with the last test added). |
| 2 E2E | PASS | `board-job run ad-pc.llm-serving-2x3070.m5k-sgl-quality -- env … RUN_ID=m4-18e63e5 ONLY="sgl-8b-w8a8_tp2_fp8kv_nopg" bash scripts/06_quality.sh` at edf1831; `12_frontier_share.py --out results/frontier_share.csv` and `09_roofline.py results/summary.csv` at c8c7cdd | Details below the table. |
| 3 Perf | n/a | | no speed claim; the ceiling scripts only divide measured values |
| 4 Numerics | n/a | | no op code |
| 5 Metrics | n/a for the code | | The change is the evaluation harness, not a model. The run's own result (the SGLang config **fails the GSM8K rule**) is a finding about that config and is reported as such below. |

**E2E evidence (layer 2):**
- **06 + 07 on SGLang (job m5k-sgl-quality, exit 0, 24 min):**
  - Server started as intended: log shows `'kv_cache_dtype': 'fp8_e4m3'`, `'attention_backend': 'flashinfer'`, `chunked_prefill_size=256`, `max_total_num_tokens=16431`.
  - Job log: `kld: collected (25 s)`, `gsm8k: … exact_match 0.8666 ± 0.0094 (559 s)`, `mmlu: … acc 0.7825 ± 0.0118 (820 s)`, `done: results/quality/m4-18e63e5`.
  - **Stage A alignment:** 65,408 positions. Against vLLM on the same checkpoint and KV dtype: mean KL 0.0254, top-1 agreement 92.8 %, perplexity 12.56 vs 12.52. Two vLLM runs of this checkpoint that differ only in KV dtype are equally far apart (KL 0.0256, 92.6 %). A shift by one position would give agreement near 0.
  - **Stage B scoring path:** one 96-token prompt sent to `/v1/completions` (echo, logprobs 1, temperature 0, as lm-eval does) and to `/generate` (temperature 1): 97 and 96 log-probabilities, `max |diff| 0.0` over the prompt, no zeros. So SGLang's greedy mode does not renormalise prompt log-probabilities.
  - **08 on the output:** `tasks_vs_ref.json` pairs all 1,319 + 1,140 questions with the BF16 reference.
  - **Server summary:** the job wrote `server.txt` with the first pattern (2 lines); it was regenerated from the kept log with 8c0781e's pattern (4 lines, the ones quoted above).
- **09:** `roofline.csv` regenerated from `summary.csv` is byte-identical (`cmp`): no M3 config has FP8 KV.
- **12:** the first 89 lines of the regenerated `frontier_share.csv` equal the old file (`diff` empty); 8 new rows, e.g. `8b-w8a8_tp2_fp8kv_nopg @ m5j-headless-becda35 … 1407.94, 3547.92, 0.397`.

**Finding from the run (not a code verdict):** SGLang W8A8 + FP8 KV against the BF16 reference: GSM8K 87.95 → 86.66, −1.29 points [−2.73, +0.15], 55 right→wrong, 38 wrong→right, McNemar p = 0.097; MMLU 77.46 → 78.25, +0.79 [−0.26, +1.84]. The pre-registered rule (drop ≤ 1.0, interval ≥ −2.0, both tasks) fails on GSM8K. Against vLLM's run of the same config: −0.83 [−2.20, +0.53], p = 0.28.

**Verdict: PASS** — the SGLang quality path ran end to end on the GPUs and produced the committed result; the ceiling scripts reproduce their old output and add the new rows from raw files; every new check fails when the code it guards is broken. Gaps: the vLLM rows of 06 were not rerun on the GPUs after the change (covered by the fake-vllm test and the local-server test of `collect`); the SGLang row's memory share (0.75) is tried only with the desktop and the notifier on GPU0.
