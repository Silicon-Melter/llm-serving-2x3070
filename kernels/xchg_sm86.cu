// H6: a 2-rank tensor-parallel all-reduce for GPUs without peer-to-peer access that sends half the bytes.
//
// Without P2P every all-reduce crosses PCIe twice (GPU -> host memory -> other GPU); one hop carries 13.5 GB/s on
// 2 x RTX 3070, and NCCL takes about two hop-times (91.8 us for 512 KB, 2.19 ms for 16.8 MB). The lossless
// alternatives measured in kernels/pcie_bench.cu are no faster. This op halves the bytes instead: each rank sends its
// BF16 partial sum as FP8 E4M3 codes with one float scale per row (the row's largest magnitude maps to 448), and
// computes  out = own partial sum (exact) + decode(other rank's codes).  It is lossy: the other rank's half carries
// about 2 % relative rounding noise, and the two ranks' results differ by that noise. Quality is checked by emulating
// exactly this arithmetic in vLLM (plugins/vllm_sm86, VLLM_SM86_AR_SIM=fp8_asym) against the BF16 reference.
//
// Per all-reduce, on the caller's stream (so it also lives in a captured CUDA graph), three kernels:
//   xchg_enc_k      one block per row: row maximum -> scale; encode; write scale and codes to shared host memory
//   xchg_wait_k     one thread: epoch += 1, publish it in my flag, wait until the other rank's flag has reached it
//   xchg_dec_add_k  one block per row: read the other rank's scale and codes, decode, add my row, write out
// Shared memory: one file in /dev/shm mapped by both worker processes and registered with CUDA as mapped pinned
// memory, so kernels read and write it directly. Two buffers per rank, picked by epoch parity: a rank starts writing
// epoch e + 2 only after the other rank has finished reading epoch e (its flag must first reach e + 1).
// Both ranks must issue the same sequence of calls with the same shapes, as tensor-parallel workers do. A wait that
// never ends gives up after SPIN_LIMIT polls and counts a timeout (xchg_timeouts) instead of hanging the GPU.
//
//   torch.ops.xchg.init(path, rank, max_rows, max_cols)     once per process, same arguments on both ranks
//   torch.ops.xchg.all_reduce(inp, out)                     inp, out: [rows, cols] BF16, contiguous, cols % 8 == 0
//   torch.ops.xchg.encode_decode(inp, out)                  out = decode(encode(inp)): the payload's rounding alone
//   torch.ops.xchg.timeouts() -> int
// Build: scripts/16_build_sm86_ops.sh (same toolchain as scaled_mm_sm86.cu).
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>

#include "torch_utils.h"  // vLLM: get_current_cuda_stream

typedef unsigned long long u64;
static const u64 SPIN_LIMIT = 1ull << 26;  // polls of a host-memory flag (about a microsecond each)
static const int THREADS = 256;            // per row; a multiple of 32

// float -> FP8 E4M3 (1 sign, 4 exponent with bias 7, 3 mantissa; largest value 448), round to nearest even, saturating
static __device__ __forceinline__ unsigned enc_e4m3(float v) {
  const unsigned sign = (__float_as_uint(v) >> 24) & 0x80u;
  const float a = fabsf(v);
  unsigned code;
  if (!(a < 448.0f)) {
    code = 0x7Eu;                                  // 448 (also for NaN and overflow)
  } else if (a < 0.015625f) {                      // below 2^-6: steps of 2^-9
    code = (unsigned)rintf(a * 512.0f);            // 0..8; 8 is the code of 2^-6
  } else {
    const unsigned bits = __float_as_uint(a);
    unsigned ex = (bits >> 23) - 127u + 7u;        // biased E4M3 exponent, 1..15
    const unsigned mant = bits & 0x7FFFFFu;
    unsigned q = mant >> 20;                       // 3 kept bits
    const unsigned rest = mant & 0xFFFFFu;         // 20 dropped bits
    if (rest > 0x80000u || (rest == 0x80000u && (q & 1u))) q++;
    if (q == 8u) {
      q = 0u;
      ex++;
    }
    code = (ex << 3) | q;
    if (code > 0x7Eu) code = 0x7Eu;
  }
  return code | sign;
}
static __device__ __forceinline__ float dec_e4m3(unsigned c) {
  const unsigned e = (c >> 3) & 15u, m = c & 7u;
  const float mag = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0.001953125f;
  return (c & 0x80u) ? -mag : mag;
}

// One block per row. Returns the row's scale: largest magnitude x float(1/448). A multiply, not a division, because
// that is what the quality emulation computed: torch on the GPU divides by a Python number as a multiply by its float
// reciprocal (the two differ by one unit in the last place for some rows, which moved 0.6 % of the FP8 codes).
static __device__ __forceinline__ float row_scale(const __nv_bfloat16* xr, int cols, float* red) {
  const int t = threadIdx.x, T = blockDim.x;
  float m = 0.0f;
  for (int i = t; i < cols; i += T) m = fmaxf(m, fabsf(__bfloat162float(xr[i])));
  for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, o));
  if ((t & 31) == 0) red[t >> 5] = m;
  __syncthreads();
  if (t < 32) {
    float v = t < (T >> 5) ? red[t] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (t == 0) red[0] = v;
  }
  __syncthreads();
  return fmaxf(red[0], 1e-30f) * (1.0f / 448.0f);
}

__global__ void xchg_enc_k(const __nv_bfloat16* __restrict__ x, int cols, unsigned char* c0, unsigned char* c1, float* s0,
                      float* s1, const u64* ctr) {
  __shared__ float red[32];
  const int row = blockIdx.x, t = threadIdx.x, T = blockDim.x;
  const int par = (int)((ctr[0] + 1) & 1);  // the epoch xchg_wait_k is about to open
  const __nv_bfloat16* xr = x + (size_t)row * cols;
  unsigned char* codes = (par ? c1 : c0) + (size_t)row * cols;
  const float scale = row_scale(xr, cols, red);
  if (t == 0) (par ? s1 : s0)[row] = scale;
  for (int w = t; w < cols / 8; w += T) {  // 8 codes per 64-bit store to host memory
    u64 pack = 0;
    for (int j = 0; j < 8; j++) pack |= (u64)enc_e4m3(__bfloat162float(xr[w * 8 + j]) / scale) << (8 * j);
    *(u64*)(codes + (size_t)w * 8) = pack;
  }
  __threadfence_system();  // my writes are visible to the other GPU before anything this thread does next
}

__global__ void xchg_wait_k(volatile u64* mine, const volatile u64* peer, u64* ctr) {
  const u64 e = ++ctr[0];
  *mine = e;
  u64 spins = 0;
  while (*peer < e)
    if (++spins > SPIN_LIMIT) {
      ++ctr[1];
      return;
    }
}

__global__ void xchg_dec_add_k(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int cols,
                          const unsigned char* c0, const unsigned char* c1, const float* s0, const float* s1,
                          const u64* ctr) {
  __shared__ float sc;
  const int row = blockIdx.x, t = threadIdx.x, T = blockDim.x;
  const int par = (int)(ctr[0] & 1);  // the epoch xchg_wait_k opened
  const __nv_bfloat16* xr = x + (size_t)row * cols;
  __nv_bfloat16* outr = out + (size_t)row * cols;
  const unsigned char* codes = (par ? c1 : c0) + (size_t)row * cols;
  if (t == 0) sc = (par ? s1 : s0)[row];
  __syncthreads();
  const float scale = sc;
  for (int w = t; w < cols / 8; w += T) {
    const u64 pack = *(const u64*)(codes + (size_t)w * 8);
    for (int j = 0; j < 8; j++)  // multiply, round, then add: no fused multiply-add, so the bits equal torch's
      outr[w * 8 + j] = __float2bfloat16(
          __fadd_rn(__bfloat162float(xr[w * 8 + j]), __fmul_rn(dec_e4m3((unsigned)(pack >> (8 * j)) & 255u), scale)));
  }
}

// out = decode(encode(x)): what the other rank receives (device memory only; for tests)
__global__ void xchg_enc_dec_k(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int cols) {
  __shared__ float red[32];
  const int row = blockIdx.x, t = threadIdx.x, T = blockDim.x;
  const __nv_bfloat16* xr = x + (size_t)row * cols;
  const float scale = row_scale(xr, cols, red);
  for (int i = t; i < cols; i += T)
    out[(size_t)row * cols + i] = __float2bfloat16(__fmul_rn(dec_e4m3(enc_e4m3(__bfloat162float(xr[i]) / scale)), scale));
}

namespace {
struct State {
  bool ready = false;
  int rank = -1;
  int64_t max_rows = 0, max_cols = 0;
  volatile u64* flag_mine = nullptr;
  const volatile u64* flag_peer = nullptr;
  unsigned char* codes[2][2];  // [rank][parity], device-visible pointers into the shared mapping
  float* scales[2][2];
  u64* ctr = nullptr;  // device memory: [0] epoch, [1] timeouts
};
State S;

void check_cuda(cudaError_t e, const char* what) {
  STD_TORCH_CHECK(e == cudaSuccess, "xchg: ", what, ": ", cudaGetErrorString(e));
}

void check_shape(torch::stable::Tensor const& inp, torch::stable::Tensor const& out) {
  STD_TORCH_CHECK(inp.dim() == 2 && out.dim() == 2 && inp.size(0) == out.size(0) && inp.size(1) == out.size(1));
  STD_TORCH_CHECK(inp.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
                  out.scalar_type() == torch::headeronly::ScalarType::BFloat16,
                  "xchg: BF16 tensors only");
  STD_TORCH_CHECK(inp.size(0) == 0 || (inp.stride(1) == 1 && out.stride(1) == 1 &&
                                       (inp.size(0) == 1 || (inp.stride(0) == inp.size(1) && out.stride(0) == out.size(1)))),
                  "xchg: tensors must be contiguous");
  STD_TORCH_CHECK(inp.size(1) % 8 == 0 && inp.size(1) >= THREADS / 8, "xchg: columns must be a multiple of 8");
}
}  // namespace

void xchg_init(std::string const& path, int64_t rank, int64_t max_rows, int64_t max_cols) {
  STD_TORCH_CHECK(!S.ready, "xchg: init called twice in one process");
  STD_TORCH_CHECK((rank == 0 || rank == 1) && max_rows > 0 && max_cols > 0 && max_cols % 8 == 0);
  const size_t page = 4096;
  const size_t codes_bytes = ((size_t)max_rows * max_cols + page - 1) / page * page;
  const size_t scale_bytes = ((size_t)max_rows * 4 + page - 1) / page * page;
  const size_t total = page + 4 * (codes_bytes + scale_bytes);
  const int fd = open(path.c_str(), O_CREAT | O_RDWR, 0600);  // either rank may come first; a new file reads as zeros
  STD_TORCH_CHECK(fd >= 0, "xchg: cannot open ", path);
  STD_TORCH_CHECK(ftruncate(fd, (off_t)total) == 0, "xchg: cannot size ", path);
  void* host = mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
  close(fd);
  STD_TORCH_CHECK(host != MAP_FAILED, "xchg: mmap failed for ", path);
  check_cuda(cudaHostRegister(host, total, cudaHostRegisterMapped | cudaHostRegisterPortable), "cudaHostRegister");
  char* dev = nullptr;
  check_cuda(cudaHostGetDevicePointer((void**)&dev, host, 0), "cudaHostGetDevicePointer");
  S.flag_mine = (volatile u64*)(dev + 512 * rank);
  S.flag_peer = (const volatile u64*)(dev + 512 * (1 - rank));
  for (int r = 0; r < 2; r++)
    for (int p = 0; p < 2; p++) {
      char* base = dev + page + (size_t)(2 * r + p) * (codes_bytes + scale_bytes);
      S.codes[r][p] = (unsigned char*)base;
      S.scales[r][p] = (float*)(base + codes_bytes);
    }
  check_cuda(cudaMalloc(&S.ctr, 16), "cudaMalloc");
  check_cuda(cudaMemset(S.ctr, 0, 16), "cudaMemset");
  S.rank = (int)rank;
  S.max_rows = max_rows;
  S.max_cols = max_cols;
  S.ready = true;
}

void xchg_all_reduce(torch::stable::Tensor const& inp, torch::stable::Tensor& out) {
  STD_TORCH_CHECK(S.ready, "xchg: init has not been called in this process");
  check_shape(inp, out);
  const int64_t rows = inp.size(0), cols = inp.size(1);
  STD_TORCH_CHECK(rows <= S.max_rows && cols <= S.max_cols && rows * cols <= S.max_rows * S.max_cols,
                  "xchg: tensor larger than the shared buffer");
  if (rows == 0) return;
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());
  const auto* x = reinterpret_cast<const __nv_bfloat16*>(inp.const_data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr());
  const int me = S.rank, peer = 1 - S.rank;
  xchg_enc_k<<<(unsigned)rows, THREADS, 0, stream>>>(x, (int)cols, S.codes[me][0], S.codes[me][1], S.scales[me][0],
                                                S.scales[me][1], S.ctr);
  xchg_wait_k<<<1, 1, 0, stream>>>(S.flag_mine, S.flag_peer, S.ctr);
  xchg_dec_add_k<<<(unsigned)rows, THREADS, 0, stream>>>(x, o, (int)cols, S.codes[peer][0], S.codes[peer][1],
                                                    S.scales[peer][0], S.scales[peer][1], S.ctr);
}

void xchg_encode_decode(torch::stable::Tensor const& inp, torch::stable::Tensor& out) {
  check_shape(inp, out);
  if (inp.size(0) == 0) return;
  const cudaStream_t stream = get_current_cuda_stream(inp.get_device_index());
  xchg_enc_dec_k<<<(unsigned)inp.size(0), THREADS, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(inp.const_data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.mutable_data_ptr()), (int)inp.size(1));
}

int64_t xchg_timeouts() {
  if (!S.ready) return 0;
  u64 c[2];
  check_cuda(cudaMemcpy(c, S.ctr, 16, cudaMemcpyDeviceToHost), "cudaMemcpy");
  return (int64_t)c[1];
}

STABLE_TORCH_LIBRARY_FRAGMENT(xchg, ops) {
  ops.def("init(str path, int rank, int max_rows, int max_cols) -> ()");
  ops.def("all_reduce(Tensor inp, Tensor! out) -> ()");
  ops.def("encode_decode(Tensor inp, Tensor! out) -> ()");
  ops.def("timeouts() -> int");
}
STABLE_TORCH_LIBRARY_IMPL(xchg, CUDA, ops) {
  ops.impl("all_reduce", TORCH_BOX(&xchg_all_reduce));
  ops.impl("encode_decode", TORCH_BOX(&xchg_encode_decode));
}
STABLE_TORCH_LIBRARY_IMPL(xchg, CompositeExplicitAutograd, ops) {
  ops.impl("init", TORCH_BOX(&xchg_init));
  ops.impl("timeouts", TORCH_BOX(&xchg_timeouts));
}
