#!/usr/bin/env bash
# H6: build kernels/<NAME>_sm86.cu into $BULK/build/lib<NAME>_sm86.so (a torch op library for the vLLM env).
#   NAME=scaled_mm (default)  vLLM's own CUTLASS INT8 GEMM with tile shapes that fit sm_86
#   NAME=xchg                 2-rank all-reduce through shared host memory with an FP8 payload
# Sources it needs, fetched if missing:
#   $BULK/src/vllm-0.34.0   (git tag v0.34.0, the installed version)   $BULK/src/cutlass-4.7.1 (the tag vLLM pins)
# Compiler: the CUDA 13.0 toolkit built by scripts/01b_jit_toolkit.sh (same runtime as the env's torch). Its own
# include directory comes first: the env's nvidia/cu13/include is needed only for cublas_v2.h, and its newer
# crt/host_runtime.h does not match this nvcc ("macro __cudaLaunch passed 2 arguments").
set -euo pipefail
BULK="${BULK:-/media/earth/SSD2/llm-serving}"; CUDA="${CUDA:-$BULK/cuda-jit-13.0/nvidia/cu13}"
NAME="${NAME:-scaled_mm}"
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$BULK/src"; OUT="${OUT:-$BULK/build/lib${NAME}_sm86.so}"
TORCH="$("$BULK/envs/serve-vllm/bin/python" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
mkdir -p "$SRC" "$(dirname "$OUT")"
[ -d "$SRC/vllm-0.34.0" ] || git clone -q --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git "$SRC/vllm-0.34.0"
[ -d "$SRC/cutlass-4.7.1" ] || git clone -q --depth 1 --branch v4.7.1 https://github.com/NVIDIA/cutlass.git "$SRC/cutlass-4.7.1"
[ "${1:-}" = "--print-cmd" ] && PRINT=echo || PRINT=""
$PRINT "$CUDA/bin/nvcc" -std=c++17 -O3 -arch=sm_86 -shared -Xcompiler -fPIC -DNDEBUG -DUSE_CUDA \
  -I"$CUDA/include" -I"$SRC/vllm-0.34.0/csrc" -I"$SRC/cutlass-4.7.1/include" -I"$SRC/cutlass-4.7.1/tools/util/include" \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" -I"$TORCH/../nvidia/cu13/include" \
  "$HERE/../kernels/${NAME}_sm86.cu" -o "$OUT" \
  -L"$CUDA/lib" -L"$TORCH/lib" -ltorch -ltorch_cpu -lc10 -Xlinker -rpath -Xlinker "$TORCH/lib"
echo "built: $OUT"
