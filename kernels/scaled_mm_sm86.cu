// H6: vLLM's INT8 scaled GEMM (CUTLASS 2.x: int8 x int8 -> int32, scaled to BF16) with thread-block tiles that fit
// an Ampere consumer GPU (sm_86), which allows 101,376 bytes of shared memory per block.
// vLLM 0.34's table for sm_80 was sized for an A100 (163 KB): for 33-64 rows it asks for <64,128,128> x 5 stages
// = 122,880 bytes, which does not fit, so every such GEMM runs on the <32,64,128> fallback tile.
// This file compiles the same kernel (vLLM's own cutlass_2x_gemm and ScaledEpilogue, unchanged) for a list of tile
// shapes, selectable at run time so they can be timed against each other:
//   torch.ops.sm86.cutlass_scaled_mm_v(out, a, b, a_scales, b_scales, variant)
// The arithmetic is integer, so every variant returns bit-identical results (checked by scripts/14 --check).
// Shared memory of a variant = stages x (TM x TK + TK x TN) bytes.
// Build: scripts/16_build_sm86_ops.sh (needs the vLLM v0.34.0 source tree and CUTLASS v4.7.1 headers).
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "cutlass/cutlass.h"

#include "quantization/w8a8/cutlass/scaled_mm_c2x.cuh"

#include "core/utils.hpp"
#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c2x.hpp"

using namespace vllm;

// Same job as vLLM's enable_sm80_to_sm89, under another name on purpose. The wrapper is part of every kernel's C++
// type, so these kernels get symbol names of their own. With vLLM's wrapper, a tile shape that vLLM's library also
// instantiates has the same symbols in both libraries, and whichever library launches it second fails with
// "Error Internal" (seen: variant 1 broke vLLM's own 17-32-row kernel in the same process).
template <typename Kernel>
struct sm86_only : Kernel {
  template <typename... Args>
  CUTLASS_DEVICE static void invoke(Args&&... args) {
#if defined __CUDA_ARCH__
#if __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
    Kernel::invoke(std::forward<Args>(args)...);
#else
    printf("This kernel only supports sm[80, 89).\n");
    asm("trap;");
#endif
#endif
  }
};

template <int TM, int TN, int TK, int WM, int WN, int WK, int Stages>
using Gemm = cutlass_2x_gemm<cutlass::arch::Sm80, sm86_only, int8_t, cutlass::bfloat16_t,
                             c2x::ScaledEpilogue, cutlass::gemm::GemmShape<TM, TN, TK>,
                             cutlass::gemm::GemmShape<WM, WN, WK>, cutlass::gemm::GemmShape<16, 8, 32>, Stages>;

// id, thread-block tile (M, N, K), warp tile (M, N, K), stages
#define SM86_VARIANTS(X)                                              \
  X(0, 16, 64, 128, 16, 64, 64, 5)   /* vLLM: 1-16 rows */            \
  X(1, 32, 64, 128, 32, 64, 64, 5)   /* vLLM: 17-32 rows, and the fallback */ \
  X(2, 128, 128, 64, 64, 64, 64, 5)  /* vLLM: above 128 rows */       \
  X(3, 64, 64, 128, 32, 64, 64, 5)   /* vLLM's sm_89 choice for 33-64 rows, N <= 8192 */ \
  X(4, 64, 128, 128, 64, 64, 64, 3)  /* vLLM's sm_89 choice for 33-64 rows, larger N */ \
  X(5, 64, 128, 128, 64, 64, 64, 4)  /* the sm_80 tile with 4 stages: 98,304 bytes */ \
  X(6, 64, 128, 64, 64, 64, 64, 5)                                    \
  X(7, 64, 64, 64, 32, 64, 64, 5)                                     \
  X(8, 16, 128, 128, 16, 64, 64, 5)                                   \
  X(9, 32, 128, 128, 32, 64, 64, 4)                                   \
  X(10, 128, 64, 64, 64, 64, 64, 5)                                   \
  X(11, 128, 128, 64, 64, 64, 64, 4)                                  \
  X(12, 256, 128, 64, 64, 64, 64, 4)                                  \
  X(13, 128, 256, 64, 64, 64, 64, 4)                                  \
  X(14, 64, 256, 64, 64, 64, 64, 4)
// (the warp tile's K must be 64: CUTLASS needs an even number, at least 2, of 32-deep MMA steps per warp iteration)

void cutlass_scaled_mm_v(torch::stable::Tensor& out, torch::stable::Tensor const& a, torch::stable::Tensor const& b,
                         torch::stable::Tensor const& a_scales, torch::stable::Tensor const& b_scales,
                         int64_t variant) {
  STD_TORCH_CHECK(a.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(b.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.scalar_type() == torch::headeronly::ScalarType::BFloat16);
  STD_TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2);
  STD_TORCH_CHECK(out.size(0) == a.size(0) && a.size(1) == b.size(0) && b.size(1) == out.size(1));
  STD_TORCH_CHECK(a.stride(1) == 1 && out.stride(1) == 1 && b.stride(0) == 1);
  STD_TORCH_CHECK(out.stride(0) % 16 == 0 && b.stride(1) % 16 == 0);
  static const int max_smem = get_cuda_max_shared_memory_per_block_opt_in(0);
  switch (variant) {
#define X(id, TM, TN, TK, WM, WN, WK, S)                                                              \
  case id: {                                                                                          \
    using G = Gemm<TM, TN, TK, WM, WN, WK, S>;                                                        \
    STD_TORCH_CHECK((int)sizeof(typename G::KernelType::SharedStorage) <= max_smem, "variant ", id,   \
                    " needs ", sizeof(typename G::KernelType::SharedStorage), " bytes of shared memory, the GPU allows ", max_smem); \
    return cutlass_gemm_caller<G>(out, a, b, a_scales, b_scales);                                     \
  }
    SM86_VARIANTS(X)
#undef X
  }
  STD_TORCH_CHECK(false, "unknown variant ", variant);
}

// The table for sm_86, from results/kernels/h6-variants/gemm_variants.json (RTX 3070, Qwen3-8B TP=2 shapes, ms per
// 36 layers, vLLM 0.34's choice -> this one): 16 rows 10.97 -> 10.56, 32 rows 11.37 -> 10.70, 61 rows 13.10 -> 11.28,
// 128 rows 16.21 -> 12.48; above 128 rows vLLM's tile is kept (within 3 %).
int64_t sm86_variant_for_rows(int64_t m) { return m <= 32 ? 9 : m <= 64 ? 4 : m <= 128 ? 11 : 2; }

// Same contract as vLLM's cutlass_scaled_mm without a bias (the caller keeps vLLM's op for anything else).
void cutlass_scaled_mm(torch::stable::Tensor& out, torch::stable::Tensor const& a, torch::stable::Tensor const& b,
                       torch::stable::Tensor const& a_scales, torch::stable::Tensor const& b_scales) {
  cutlass_scaled_mm_v(out, a, b, a_scales, b_scales, sm86_variant_for_rows(a.size(0)));
}

STABLE_TORCH_LIBRARY_FRAGMENT(sm86, ops) {
  ops.def("cutlass_scaled_mm_v(Tensor! out, Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, int variant) -> ()");
  ops.def("cutlass_scaled_mm(Tensor! out, Tensor a, Tensor b, Tensor a_scales, Tensor b_scales) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(sm86, CUDA, ops) {
  ops.impl("cutlass_scaled_mm_v", TORCH_BOX(&cutlass_scaled_mm_v));
  ops.impl("cutlass_scaled_mm", TORCH_BOX(&cutlass_scaled_mm));
}
