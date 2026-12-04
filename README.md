# Serving LLMs on 2 × RTX 3070 (8 GB, PCIe, no NVLink)

On two RTX 3070 8 GB cards in a second-hand desktop (Ryzen 9 5950X, 64 GB RAM), Qwen3-8B serves **64 users at
1,582 tokens/s with checked output quality**. That is **19.2 % above vLLM as shipped** and 44.6 % of what the hardware
allows.

Cheaper LLM serving is usually framed as a model problem: smaller models, fewer bits. This study looks at the other
half: how much of an ordinary machine the serving stack actually uses, where the rest is lost, and how much of it
can be recovered with an understanding of the GPU, its memory and the link between the cards.

Write-up with charts: **[noppawit-earth.github.io/projects/llm-serving-2x3070](https://noppawit-earth.github.io/projects/llm-serving-2x3070/)**

## The question

With two 8 GB consumer GPUs and no NVLink, when is it worth splitting a model across both cards, and how?

- **Tensor parallel (TP):** every layer is split across both cards, which exchange partial results 72 times per token.
- **Pipeline parallel (PP):** the first half of the layers on one card, the second half on the other.
- **Two replicas (DP):** each card runs its own full copy of the model.

The usual advice (two replicas win whenever the model fits on one card) comes from 24 GB cards. On GeForce cards
direct card-to-card transfers are blocked, so every exchange takes two hops through host memory.

## Results

### Headline: Qwen3-8B INT8 (W8A8), FP8 KV cache, TP=2, 64 users

| Configuration | Tokens/s | Share of 3,548 ceiling | Run folder |
|---|---:|---:|---|
| vLLM 0.34 as shipped | 1,327.8 | 37.4 % | `results/vllm/m6g-ctl-c774099` |
| + INT8 tiles for sm_86 + 8-bit exchange | **1,582.3** | **44.6 %** | `results/vllm/m6g-both-c774099` |
| + phase 1 (same session, 1 repeat, not yet confirmed) | 1,702.3 | 48.0 % | `results/vllm/h7d-*-1544c53` |

Two repeats per headline row, GPUs otherwise idle; the repeats agree within 0.5 %. The ceiling is worked out from
memory bandwidth alone (`scripts/09_roofline.py`).

| Quality vs BF16 | BF16 | This setup | Difference [95 % CI] | Rule (≥ −1.0, CI low ≥ −2.0) |
|---|---:|---:|---:|---|
| GSM8K, all 1,319 | 87.95 % | 87.49 % | −0.45 [−1.82, +0.91] | passes |
| MMLU, 57 × 20 | 77.46 % | 77.98 % | +0.53 [−0.61, +1.67] | passes |

From `results/quality/m4-18e63e5/8b-w8a8_tp2_fp8kv+xchg`. Phase 1 leaves every output token unchanged
(`results/identity/h7-same-p1b`), so this result carries over to it.

### Layout: TP vs two replicas vs one card (Qwen3-8B AWQ, tokens/s)

| Layout | KV cache (tokens) | 1 user | 4 | 16 | 64 |
|---|---:|---:|---:|---:|---:|
| One card | 6,912 | 69.3 | 225.1 | 350.8 | 356.6 |
| Tensor parallel | 50,688 | 109.0 | 335.7 | 717.8 | 947.0 |
| Two replicas | 5,568 each | 69.2 | 254.3 | 642.7 | 624.4 |

On 8 GB the KV cache decides: each replica of the 8B model holds about 7 requests. With **Qwen3-4B** (about 29 per
card) the result reverses: two replicas 1,801 tokens/s against 1,403 for TP at 64 users. PP was 14–40 % behind TP at
every load.

### Format (Qwen3-8B, TP=2, 64 users, tokens/s)

| Format | BF16 KV | FP8 KV | Quality rule |
|---|---:|---:|---|
| AWQ INT4 | 895.5 | 1,025.2 | fails (GSM8K −1.67) |
| FP8 weights (W8A16 on Ampere) | 675.7 | | |
| INT8 weights and activations | 829.3 | 1,086.0 | passes |

The 3070 has no FP8 maths, so FP8 weights save memory but not time. INT8 only beat AWQ once the KV cache was 8-bit too.

### Where the time went (one 64-user decode wave, stock vLLM)

| Kernel class | Share | Cause found |
|---|---:|---|
| INT8 matrix multiplies | 43 % | vLLM's 64-row tile needs 122,880 B of shared memory; sm_86 allows ~99 KB, so it silently falls back to a 32-row tile that reads every weight column twice |
| Exchanges between cards (NCCL) | 37 % | two hops through host memory; no NCCL setting beat the default, and a copy-engine rewrite measured slower (130.6 vs 91.8 µs at 512 KB) |
| Attention | 9 % | at 83 % of its bound |
| Output layer | 3 % | at 94 % of its bound |

### Against published community results

| Target | Community best | Ours |
|---|---|---|
| Qwen3-14B, 1 user, 2 cards (llama.cpp) | 79.64 tok/s on 2 × 5060 Ti 16 GB | 75.97 (not beaten) |
| 8B 4-bit, 1 user, one 3070 | 72.79 | **80.53** |
| 8B, 2 cards, 64 users | 1,646 on 2 × 5060 Ti 16 GB (28 % of its ceiling) | 1,582 (**44.6 %** of ours) |
| Qwen3-4B AWQ, one 8 GB card, 32 users | 1,341 on a 4060 Ti 8 GB | **1,941** |

Sources and ceilings: `results/frontier_sources.md`, `results/frontier_share.csv`. Other engines: SGLang reached 1,408
tokens/s but failed the GSM8K rule (−1.29); llama.cpp is faster for one user (122.6 vs 110.0 tokens/s, 8B, tensor split).

## What's in here

Two CUDA kernels and a vLLM plugin, each off unless its environment variable is set, so stock vLLM is one unset
variable away.

| Switch | What it does | Effect | Output |
|---|---|---|---|
| `VLLM_SM86_OPS` | vLLM's own CUTLASS INT8 GEMM (`kernels/scaled_mm_sm86.cu`) compiled with 15 tile shapes that fit sm_86 | +3.9 % at 64 users | bit-identical |
| `VLLM_SM86_XCHG` | 2-rank all-reduce (`kernels/xchg_sm86.cu`): FP8 codes + one scale per row through pinned host memory; each rank adds its own half exactly | +14.3 % on top (97.5 → 56.0 µs per exchange) | lossy, passes the quality rule |
| same library, phase 1 | 16-byte loads/stores, one fence per block (NCCL's pattern) | 61.6 → 51.5 µs per exchange | bit-identical |
| `VLLM_SM86_GREEDY_TOP` | greedy steps: each rank takes its own top token, full logits never gathered | −1.2 ms per step | token-identical |
| `VLLM_SM86_EMBED_HOST` | input embedding table in pinned host memory | +0.58 GiB KV per card | token-identical |

```
kernels/   scaled_mm_sm86.cu, xchg_sm86.cu, pcie_bench.cu
plugins/   vllm_sm86 (the switches above)
scripts/   00–18: hardware facts, setup, NCCL, sweeps (vLLM, SGLang, llama.cpp), analysis, quality, roofline,
           profiling and trace breakdown, kernel builds and checks, token identity
tests/     128 tests (pytest)
results/   every raw file behind every number; each table row names its run folder
reports/   verification reports, one per code change
```

## Method

- **Predictions first.** Each hypothesis (H1–H7) was written down with its falsification line before the run that
  tested it; misses are recorded next to the result. Three predictions were wrong (H3, H6 as stated, and INT8 beating
  AWQ without an FP8 KV cache).
- **Quality gate fixed in advance:** GSM8K and MMLU within −1.0 point of BF16, 95 % CI lower end ≥ −2.0. A KL-divergence
  gate was dropped after its noise floor (4.3e-6) failed every quantised model; KL is reported as a ranking. This change
  was made after seeing results and is stated as such.
- **Five checks per code change** (`reports/swe-verify-*.md`): unit tests with a weakened-test audit and red-green
  mutations; an end-to-end server run; a timed A/B against a threshold written beforehand; a numerical check against a
  reference (bit-exact where the change claims to be lossless); unchanged outputs or a fresh quality run.
- **Workload:** random 512-token prompts, 256-token answers, greedy, prefix caching off, EOS ignored; 1/4/16/64 users,
  8 prompts per user per point, warm-up first.

**How the work was split.** AI coding agents (Claude Code) did the hands-on work: writing the kernels and scripts,
running benchmarks and the profiler, and searching published results. I asked the questions, wrote the predictions and
pass lines, reviewed every result against the raw files, and decided what to try next and what to drop.

## Hardware

| | |
|---|---|
| GPUs | 2 × RTX 3070 8 GB (Ampere sm_86, 448 GB/s, 162.6 TOPS INT8, no FP8/FP4 units) |
| Link | PCIe Gen4 x8/x8, no NVLink, P2P blocked by the driver (exchanges go through host memory) |
| Host | Ryzen 9 5950X, 64 GB DDR4 (second-hand), one NUMA node; the desktop runs on GPU0 |
| Software | vLLM 0.34, NVIDIA driver 595, CUDA 13.0 |

Measured link: 11.6 µs per 8 KB exchange (latency-bound), about 5.5–7.5 GB/s for large ones.

## Reproduce

```bash
bash scripts/00_hw_facts.sh > results/hw.txt
bash scripts/01_setup.sh                       # envs, vLLM, SGLang, nccl-tests, CUDA 13.0 JIT toolkit

# build the two kernels and install the plugin
NAME=xchg bash scripts/16_build_sm86_ops.sh && bash scripts/16_build_sm86_ops.sh
$BULK/envs/serve-vllm/bin/pip install -e plugins/vllm_sm86

# headline run; without SERVER_ENV the same command runs vLLM as shipped
SERVER_ENV="VLLM_DISABLE_COMPILE_CACHE=1 VLLM_SM86_OPS=$BULK/build/libscaled_mm_sm86.so VLLM_SM86_XCHG=$BULK/build/libxchg_sm86.so VLLM_SM86_GREEDY_TOP=1 VLLM_SM86_EMBED_HOST=1" \
  ONLY=8b-w8a8_tp2_fp8kv CONC="1 16 64" REPEAT=2 bash scripts/03_sweep_vllm.sh

python3 -m pytest tests -q
```

Quality: `scripts/06_quality.sh` then `scripts/08_quality_compare.py`. Profiles: `scripts/10_profile_tp.sh` and
`scripts/11_trace_breakdown.py`. The original plan is in `BRIEF.md`.

## Limitations

- One machine. Synthetic load (random tokens, greedy decoding); the greedy shortcut falls back to vLLM's sampler for
  other requests.
- Phase 1 (+7.8 %) is one same-session run; the 2-repeat confirmation is pending.
- At 64 users the p99 time to first token is about 4 s.
- 1,319 GSM8K questions can't resolve effects under about one point; thinking mode was off.
- BF16 → FP8 KV moved GSM8K by −1.29 [−2.58, 0.00] (p = 0.064) inside vLLM: not established, and the configuration still
  passes.
- The one-fence encode follows NCCL's memory-ordering pattern; tests (0 faults so far) can't prove ordering.
- Community cards have twice the memory, 8× the L2 cache and FP4 units: compare shares of ceiling, not raw numbers.
