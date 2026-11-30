// H6: what the PCIe path through host memory can carry between two GPUs that have no peer-to-peer access.
// NCCL's all-reduce on this path takes 91 us for 512 KB and 2.19 ms for 16.8 MB (7.65 GB/s). This program measures
// the pieces a 2-rank all-reduce is made of, each for a list of message sizes:
//   memcpy   cudaMemcpyAsync device->host and host->device (pinned memory), one GPU and both GPUs at once
//   kernel   a GPU kernel that writes to / reads from host memory mapped into the GPU's address space
//   exchange the whole 2-rank all-reduce as a direct exchange: each GPU writes its buffer to host memory, publishes
//            an epoch flag, waits for the other GPU's flag, then reads the other buffer and adds it to its own.
//            3 kernels per GPU per round, no CPU work between them (so it can live in a CUDA graph).
// Output: one CSV line per measurement: test,variant,bytes,us,GB_per_s   (us = median of the repeats)
// Build + run: scripts/15_pcie_bench.sh
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));              \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

typedef unsigned long long u64;
static const u64 SPIN_LIMIT = 1ull << 31;  // a flag wait gives up after this many polls instead of hanging forever

// n 8-byte words; neighbouring threads touch neighbouring words
__global__ void copy_k(const u64* __restrict__ src, u64* __restrict__ dst, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) dst[i] = src[i];
}
// x += h, 16-bit lanes (the memory traffic of a BF16 add)
__global__ void add_k(const u64* __restrict__ h, u64* __restrict__ x, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    u64 a = x[i], b = h[i];
    x[i] = ((a & 0x7fff7fff7fff7fffull) + (b & 0x7fff7fff7fff7fffull)) ^ ((a ^ b) & 0x8000800080008000ull);
  }
}
// one thread: publish my epoch, wait until the other GPU has published the same one
__global__ void publish_wait_k(volatile u64* mine, const volatile u64* peer, u64* ctr, u64* timeouts) {
  u64 e = ++(*ctr);
  *mine = e;
  u64 spins = 0;
  while (*peer < e)
    if (++spins > SPIN_LIMIT) {
      ++(*timeouts);
      return;
    }
}

struct Gpu {
  int id;
  cudaStream_t s;
  u64* x;        // device buffer
  u64* h[2];     // my two host buffers (written by me, read by the other GPU), device-visible pointers
  u64* hp[2];    // the other GPU's host buffers
  u64* flag;     // my epoch flag in host memory
  u64* pflag;    // the other GPU's flag
  u64* ctr;      // device: epoch counter
  u64* timeouts; // device
};

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static double now_us() {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void line(const char* test, const char* variant, size_t bytes, double us) {
  printf("%s,%s,%zu,%.2f,%.3f\n", test, variant, bytes, us, bytes / us / 1e3);
  fflush(stdout);
}

// run f(gpu) on both GPUs at the same moment; returns the slower GPU's time in us
template <typename F>
static double both(Gpu* g, F f) {
  std::atomic<int> ready(0);
  std::atomic<bool> go(false);
  double t[2];
  std::thread th[2];
  for (int r = 0; r < 2; r++)
    th[r] = std::thread([&, r] {
      CK(cudaSetDevice(g[r].id));
      ready++;
      while (!go.load()) {}
      double t0 = now_us();
      f(g[r]);
      CK(cudaStreamSynchronize(g[r].s));
      t[r] = now_us() - t0;
    });
  while (ready.load() < 2) {}
  go = true;
  th[0].join();
  th[1].join();
  return std::max(t[0], t[1]);
}

int main(int argc, char** argv) {
  int K = 20, REP = 15, blocks = 8, threads = 512;
  bool sweep = false;
  std::vector<size_t> sizes = {65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432};
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--blocks")) blocks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sweep")) sweep = true;
    else if (!strcmp(argv[i], "--rounds")) K = atoi(argv[++i]);
  }
  const size_t MAXB = sizes.back();
  Gpu g[2];
  u64* host[4];
  u64* flags;
  // pinned host memory usable from both CUDA contexts and mapped into both GPUs' address spaces
  CK(cudaSetDevice(0));
  for (int i = 0; i < 4; i++) CK(cudaHostAlloc((void**)&host[i], MAXB, cudaHostAllocPortable | cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&flags, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
  memset(flags, 0, 4096);
  for (int i = 0; i < 4; i++) memset(host[i], 1, MAXB);
  for (int r = 0; r < 2; r++) {
    g[r].id = r;
    CK(cudaSetDevice(r));
    CK(cudaStreamCreate(&g[r].s));
    CK(cudaMalloc(&g[r].x, MAXB));
    CK(cudaMemset(g[r].x, 1, MAXB));
    CK(cudaMalloc(&g[r].ctr, 16));
    CK(cudaMemset(g[r].ctr, 0, 16));
    g[r].timeouts = g[r].ctr + 1;
    for (int b = 0; b < 2; b++) {
      CK(cudaHostGetDevicePointer((void**)&g[r].h[b], host[2 * r + b], 0));
      CK(cudaHostGetDevicePointer((void**)&g[r].hp[b], host[2 * (1 - r) + b], 0));
    }
    u64* f;
    CK(cudaHostGetDevicePointer((void**)&f, flags, 0));
    g[r].flag = f + 64 * r;        // separate cache lines
    g[r].pflag = f + 64 * (1 - r);
  }
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, 0));
  fprintf(stderr, "gpu %s, sm_%d%d, max shared memory per block (opt-in) %zu B, unified addressing %d\n", p.name,
          p.major, p.minor, p.sharedMemPerBlockOptin, p.unifiedAddressing);

  auto time_one = [&](Gpu& a, auto enqueue) {  // K operations back to back on one GPU, one sync
    CK(cudaSetDevice(a.id));
    std::vector<double> v;
    for (int rep = 0; rep < REP; rep++) {
      double t0 = now_us();
      for (int k = 0; k < K; k++) enqueue(a, k);
      CK(cudaStreamSynchronize(a.s));
      v.push_back((now_us() - t0) / K);
    }
    return median(v);
  };
  auto time_both = [&](auto enqueue) {
    std::vector<double> v;
    for (int rep = 0; rep < REP; rep++)
      v.push_back(both(g, [&](Gpu& a) { for (int k = 0; k < K; k++) enqueue(a, k); }) / K);
    return median(v);
  };

  std::vector<std::pair<int, int>> cfgs = {{blocks, threads}};
  if (sweep) cfgs = {{1, 256}, {1, 1024}, {2, 512}, {4, 512}, {8, 512}, {16, 512}, {46, 512}, {92, 1024}};
  for (size_t B : sizes) {
    size_t n = B / 8;
    if (!sweep) {
      for (int r = 0; r < 2; r++) {
        char nm[32];
        snprintf(nm, 32, "d2h_gpu%d", r);
        line("memcpy", nm, B, time_one(g[r], [&](Gpu& a, int) { CK(cudaMemcpyAsync(host[2 * a.id], a.x, B, cudaMemcpyDeviceToHost, a.s)); }));
        snprintf(nm, 32, "h2d_gpu%d", r);
        line("memcpy", nm, B, time_one(g[r], [&](Gpu& a, int) { CK(cudaMemcpyAsync(a.x, host[2 * a.id], B, cudaMemcpyHostToDevice, a.s)); }));
      }
      line("memcpy", "d2h_both", B, time_both([&](Gpu& a, int) { CK(cudaMemcpyAsync(host[2 * a.id], a.x, B, cudaMemcpyDeviceToHost, a.s)); }));
      line("memcpy", "h2d_both", B, time_both([&](Gpu& a, int) { CK(cudaMemcpyAsync(a.x, host[2 * a.id], B, cudaMemcpyHostToDevice, a.s)); }));
      // the two hops of one direction at once: GPU0 uploads its buffer while GPU1 downloads another
      line("memcpy", "d2h_gpu0+h2d_gpu1", B, time_both([&](Gpu& a, int) {
        if (a.id == 0) CK(cudaMemcpyAsync(host[0], a.x, B, cudaMemcpyDeviceToHost, a.s));
        else CK(cudaMemcpyAsync(a.x, host[1], B, cudaMemcpyHostToDevice, a.s));
      }));
      // a store-and-forward exchange with the copy engine: both upload, then both download (CPU waits in between)
      {
        std::vector<double> v;
        for (int rep = 0; rep < REP; rep++) {
          double t = 0;  // transfer time only (both() starts its clock after its threads exist)
          for (int k = 0; k < 4; k++) {
            t += both(g, [&](Gpu& a) { CK(cudaMemcpyAsync(host[2 * a.id], a.x, B, cudaMemcpyDeviceToHost, a.s)); });
            t += both(g, [&](Gpu& a) { CK(cudaMemcpyAsync(a.x, host[2 * (1 - a.id)], B, cudaMemcpyHostToDevice, a.s)); });
          }
          v.push_back(t / 4);
        }
        line("memcpy", "exchange_cpu_driven", B, median(v));
      }
    }
    for (auto cfg : cfgs) {
      int bl = cfg.first, th = cfg.second;
      char nm[64];
      for (int r = 0; r < (sweep ? 1 : 2); r++) {
        snprintf(nm, 64, "write_gpu%d_%dx%d", r, bl, th);
        line("kernel", nm, B, time_one(g[r], [&](Gpu& a, int) { copy_k<<<bl, th, 0, a.s>>>(a.x, a.h[0], n); }));
        snprintf(nm, 64, "read_gpu%d_%dx%d", r, bl, th);
        line("kernel", nm, B, time_one(g[r], [&](Gpu& a, int) { copy_k<<<bl, th, 0, a.s>>>(a.h[0], a.x, n); }));
      }
      snprintf(nm, 64, "write_both_%dx%d", bl, th);
      line("kernel", nm, B, time_both([&](Gpu& a, int) { copy_k<<<bl, th, 0, a.s>>>(a.x, a.h[0], n); }));
      snprintf(nm, 64, "read_both_%dx%d", bl, th);
      line("kernel", nm, B, time_both([&](Gpu& a, int) { copy_k<<<bl, th, 0, a.s>>>(a.h[0], a.x, n); }));
      // the all-reduce: write mine, publish + wait, read the other's and add. Double buffer by round parity.
      for (int half = 0; half < 2; half++) {  // half = 1: half the bytes over PCIe (an INT8 payload for BF16 data)
        size_t nn = half ? n / 2 : n;
        snprintf(nm, 64, "%s_%dx%d", half ? "direct_half_bytes" : "direct", bl, th);
        line("exchange", nm, B, time_both([&](Gpu& a, int k) {
          copy_k<<<bl, th, 0, a.s>>>(a.x, a.h[k & 1], nn);
          publish_wait_k<<<1, 1, 0, a.s>>>(a.flag, a.pflag, a.ctr, a.timeouts);
          add_k<<<bl, th, 0, a.s>>>(a.hp[k & 1], a.x, nn);
        }));
      }
    }
  }
  for (int r = 0; r < 2; r++) {
    u64 c[2];
    CK(cudaSetDevice(r));
    CK(cudaMemcpy(c, g[r].ctr, 16, cudaMemcpyDeviceToHost));
    fprintf(stderr, "gpu%d: %llu exchange rounds, %llu flag timeouts\n", r, c[0], c[1]);
    if (c[1]) return 2;
  }
  return 0;
}
