#!/usr/bin/env bash
# H6: build and run kernels/pcie_bench.cu: what the PCIe path through host memory can carry between the two GPUs
# (copy engine, kernels reading / writing mapped host memory, and a direct 2-rank exchange), next to NCCL's 91 us for
# 512 KB and 2.19 ms for 16.8 MB. Uses the CUDA 13.0 toolkit built by scripts/01b_jit_toolkit.sh.
#   bash scripts/15_pcie_bench.sh            # -> results/pcie/<run>/sweep.csv (kernel launch shapes), bench.csv
# Needs about 0.3 GB on each GPU.
set -euo pipefail
BULK="${BULK:-/media/earth/SSD2/llm-serving}"; CUDA="${CUDA:-$BULK/cuda-jit-13.0/nvidia/cu13}"
HERE="$(cd "$(dirname "$0")" && pwd)"; BIN="$BULK/build/pcie_bench"; mkdir -p "$(dirname "$BIN")"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"; OUT="results/pcie/$RUN_ID"; mkdir -p "$OUT"
"$CUDA/bin/nvcc" -O3 -std=c++17 -arch=sm_86 "$HERE/../kernels/pcie_bench.cu" -o "$BIN" -L"$CUDA/lib" -lpthread   # the pip toolkit keeps its libraries in lib, not lib64
export LD_LIBRARY_PATH="$CUDA/lib:${LD_LIBRARY_PATH:-}"
{ echo "run_id $RUN_ID"; echo "commit $(git rev-parse --short HEAD 2>/dev/null)"; echo "started $(date -Is)"
  nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.width.current,memory.used --format=csv,noheader; } > "$OUT/run.txt"
# 1) which launch shape (blocks x threads) moves bytes fastest, at a decode-size and a prefill-size message
taskset -c "${CPUSET:-0-19}" "$BIN" --sweep > "$OUT/sweep.csv" 2> "$OUT/sweep.log"
BEST=$(awk -F, '$1=="exchange" && $2 ~ /^direct_[0-9]/ && $3==524288 {print $4, $2}' "$OUT/sweep.csv" | sort -n | head -1 | cut -d" " -f2 | sed 's/direct_//')
echo "fastest launch shape for a 512 KB exchange: $BEST" | tee -a "$OUT/run.txt"
# 2) everything at that shape
taskset -c "${CPUSET:-0-19}" "$BIN" --blocks "${BEST%x*}" --threads "${BEST#*x}" > "$OUT/bench.csv" 2> "$OUT/bench.log"
cat "$OUT/bench.log"
echo "done: $OUT"
