// H6: what the PCIe path through host memory can carry between two GPUs that have no peer-to-peer access.
// NCCL's all-reduce on this path takes 91 us for 512 KB and 2.19 ms for 16.8 MB (7.65 GB/s). This program measures
// the pieces a 2-rank all-reduce is made of, each for a list of message sizes:
//   memcpy   cudaMemcpyAsync device->host and host->device (pinned memory), one GPU and both GPUs at once
//   kernel   a GPU kernel that writes to / reads from host memory mapped into the GPU's address space
//   exchange the whole 2-rank all-reduce as a direct exchange: each GPU writes its buffer to host memory, publishes
//            an epoch flag, waits for the other GPU's flag, then reads the other buffer and adds it to its own.
//            3 kernels per GPU per round, no CPU work between them (so it can live in a CUDA graph).
//   pipelined the same exchange in one kernel per GPU, upload and download overlapping: some thread blocks copy
//            chunks to host memory and set a flag per chunk, the others wait for the other GPU's flags and write
//            out = mine + other. Every timing is followed by rounds on random data whose sums are checked.
//   copy-engine exchange (--ce): the exchange with cudaMemcpyAsync on two streams per GPU, in chunks. Stream 1
//            uploads chunk i and a 1-thread kernel sets its flag; stream 2 waits for the other GPU's flag of chunk i
//            and downloads it; then one kernel adds. The copy engine moves bytes in both directions at once
//            (duplex test: 1.14-1.19 hop-times), which two kernels do not.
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
static __device__ __forceinline__ u64 lane_add(u64 a, u64 b);
// x += h, 16-bit lanes (the memory traffic of a BF16 add)
__global__ void add_k(const u64* __restrict__ h, u64* __restrict__ x, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    x[i] = lane_add(x[i], h[i]);
  }
}
static __device__ __forceinline__ u64 lane_add(u64 a, u64 b) {  // 4 x 16-bit lanes, no carry between lanes
  return ((a & 0x7fff7fff7fff7fffull) + (b & 0x7fff7fff7fff7fffull)) ^ ((a ^ b) & 0x8000800080008000ull);
}
static __device__ __forceinline__ u64 mix(u64 i, u64 seed) {  // splitmix64: test data that differs every round
  u64 z = i + seed * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
__global__ void fill_k(u64* x, size_t n, u64 seed) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) x[i] = mix(i, seed);
}
__global__ void check_k(const u64* out, size_t n, u64 seed_a, u64 seed_b, u64* mismatches) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    if (out[i] != lane_add(mix(i, seed_a), mix(i, seed_b))) atomicAdd(mismatches, 1ull);
}
// The pipelined exchange. The message is cut into chunks of cw words. Blocks [0, nb) upload: block w copies chunks
// w, w + nb, ... of x to my host buffer and writes the epoch into each chunk's flag when the chunk is complete
// (__threadfence_system orders every thread's data writes before the flag write, as seen from the other GPU).
// Blocks [nb, 2 nb) download: block r waits for the other GPU's flag of chunks r, r + nb, ... and writes
// out = x + other. Uploading blocks never wait, so the GPUs cannot block each other as long as uploads get to run:
// the launch (2 nb blocks) stays far below what the GPU runs at once.
__global__ void xchg_k(const u64* __restrict__ x, u64* __restrict__ out, u64* __restrict__ hmine,
                       const u64* __restrict__ hpeer, volatile u64* fmine, const volatile u64* fpeer, const u64* ctr,
                       u64* timeouts, size_t n, size_t cw, int nb) {
  const u64 e = *ctr + 1;  // bump_k adds 1 after this kernel
  const int b = blockIdx.x, t = threadIdx.x, T = blockDim.x;
  const size_t nchunks = (n + cw - 1) / cw;
  if (b < nb) {
    for (size_t c = b; c < nchunks; c += nb) {
      size_t lo = c * cw, hi = lo + cw < n ? lo + cw : n;
      for (size_t i = lo + t; i < hi; i += T) hmine[i] = x[i];
      __threadfence_system();
      __syncthreads();
      if (t == 0) fmine[c] = e;
    }
  } else {
    __shared__ int bad;
    for (size_t c = b - nb; c < nchunks; c += nb) {
      if (t == 0) {
        u64 spins = 0;
        bad = 0;
        while (fpeer[c] != e)
          if (++spins > SPIN_LIMIT) {
            bad = 1;
            break;
          }
      }
      __syncthreads();
      if (bad) {
        if (t == 0) atomicAdd(timeouts, 1ull);
        return;
      }
      size_t lo = c * cw, hi = lo + cw < n ? lo + cw : n;
      for (size_t i = lo + t; i < hi; i += T) out[i] = lane_add(x[i], hpeer[i]);
    }
  }
}
__global__ void bump_k(u64* ctr) { ++(*ctr); }
// copy-engine exchange: one thread sets / waits for a chunk flag; the epoch is ctr + 1 until bump_k runs
__global__ void chunk_publish_k(volatile u64* f, const u64* ctr) { *f = *ctr + 1; }
__global__ void chunk_wait_k(const volatile u64* f, const u64* ctr, u64* timeouts) {
  const u64 e = *ctr + 1;
  u64 spins = 0;
  while (*f != e)
    if (++spins > SPIN_LIMIT) {
      atomicAdd(timeouts, 1ull);
      return;
    }
}
__global__ void sum_k(const u64* __restrict__ x, const u64* __restrict__ t, u64* __restrict__ out, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) out[i] = lane_add(x[i], t[i]);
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
  cudaStream_t s2;  // second stream, for upload and download at the same time on one GPU
  u64* x;        // device buffer
  u64* h[2];     // my two host buffers (written by me, read by the other GPU), device-visible pointers
  u64* hp[2];    // the other GPU's host buffers
  u64* flag;     // my epoch flag in host memory
  u64* pflag;    // the other GPU's flag
  u64* ctr;      // device: epoch counter
  u64* timeouts; // device
  u64* out;      // device: result of the pipelined exchange
  u64* fl[2];    // host: my per-chunk flags, by round parity
  u64* pfl[2];   // host: the other GPU's
  u64* pctr;     // device: epoch counter of the pipelined exchange
  u64* mism;     // device: wrong words found by check_k
  u64* tmp;      // device: what the copy-engine exchange downloaded
  cudaEvent_t ev_fork, ev_join;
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
  bool sweep = false, pipe_sweep = false, duplex = false, ce = false;
  int pnb = 8, pth = 512;
  size_t pchunk = 32768;  // bytes
  std::vector<size_t> sizes = {65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608, 16777216, 33554432};
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--blocks")) blocks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--sweep")) sweep = true;
    else if (!strcmp(argv[i], "--rounds")) K = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--pipe-sweep")) pipe_sweep = true;
    else if (!strcmp(argv[i], "--duplex")) duplex = true;
    else if (!strcmp(argv[i], "--ce")) ce = true;
    else if (!strcmp(argv[i], "--pipe")) { pnb = atoi(argv[++i]); pth = atoi(argv[++i]); pchunk = atol(argv[++i]); }
  }
  const size_t MAXB = sizes.back();
  Gpu g[2];
  u64* host[4];
  u64* flags;
  u64* cflags;                       // per-chunk flags: [gpu][parity][chunk]
  const size_t MAXCHUNKS = 8192;     // chunks are at least MAXB / MAXCHUNKS bytes
  // pinned host memory usable from both CUDA contexts and mapped into both GPUs' address spaces
  CK(cudaSetDevice(0));
  for (int i = 0; i < 4; i++) CK(cudaHostAlloc((void**)&host[i], MAXB, cudaHostAllocPortable | cudaHostAllocMapped));
  CK(cudaHostAlloc((void**)&flags, 4096, cudaHostAllocPortable | cudaHostAllocMapped));
  memset(flags, 0, 4096);
  CK(cudaHostAlloc((void**)&cflags, 4 * MAXCHUNKS * 8, cudaHostAllocPortable | cudaHostAllocMapped));
  memset(cflags, 0, 4 * MAXCHUNKS * 8);
  for (int i = 0; i < 4; i++) memset(host[i], 1, MAXB);
  for (int r = 0; r < 2; r++) {
    g[r].id = r;
    CK(cudaSetDevice(r));
    CK(cudaStreamCreate(&g[r].s));
    CK(cudaStreamCreate(&g[r].s2));
    CK(cudaMalloc(&g[r].x, MAXB));
    CK(cudaMemset(g[r].x, 1, MAXB));
    CK(cudaMalloc(&g[r].out, MAXB));
    CK(cudaMalloc(&g[r].tmp, MAXB));
    CK(cudaEventCreateWithFlags(&g[r].ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g[r].ev_join, cudaEventDisableTiming));
    CK(cudaMalloc(&g[r].ctr, 32));
    CK(cudaMemset(g[r].ctr, 0, 32));
    g[r].timeouts = g[r].ctr + 1;
    g[r].pctr = g[r].ctr + 2;
    g[r].mism = g[r].ctr + 3;
    u64* cf;
    CK(cudaHostGetDevicePointer((void**)&cf, cflags, 0));
    for (int b = 0; b < 2; b++) {
      g[r].fl[b] = cf + (2 * r + b) * MAXCHUNKS;
      g[r].pfl[b] = cf + (2 * (1 - r) + b) * MAXCHUNKS;
    }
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

  // pipelined exchange of B bytes (cut to `frac` of them: 2 = an INT8 payload): time per round, then 40 checked rounds
  auto pipelined = [&](size_t B, int nb, int th, size_t chunk, int frac) {
    size_t n = B / 8 / frac, cw = std::max(chunk, MAXB / MAXCHUNKS) / 8;
    char nm[64];
    snprintf(nm, 64, "%s_%dx%d_c%zuK", frac == 2 ? "pipelined_half_bytes" : "pipelined", nb, th, cw * 8 / 1024);
    line("exchange", nm, B, time_both([&](Gpu& a, int k) {
      xchg_k<<<2 * nb, th, 0, a.s>>>(a.x, a.out, a.h[k & 1], a.hp[k & 1], a.fl[k & 1], a.pfl[k & 1], a.pctr, a.timeouts, n, cw, nb);
      bump_k<<<1, 1, 0, a.s>>>(a.pctr);
    }));
    both(g, [&](Gpu& a) {
      for (int v = 0; v < 40; v++) {   // an even number of rounds keeps the parity of k and of the epoch in step
        u64 sa = 1000 + 2 * v + a.id, sb = 1000 + 2 * v + (1 - a.id);
        fill_k<<<64, 256, 0, a.s>>>(a.x, n, sa);
        xchg_k<<<2 * nb, th, 0, a.s>>>(a.x, a.out, a.h[v & 1], a.hp[v & 1], a.fl[v & 1], a.pfl[v & 1], a.pctr, a.timeouts, n, cw, nb);
        bump_k<<<1, 1, 0, a.s>>>(a.pctr);
        check_k<<<64, 256, 0, a.s>>>(a.out, n, sa, sb, a.mism);
      }
    });
  };
  if (ce) {
    // one round of the copy-engine exchange of nbytes in C chunks (round parity picks the host buffer)
    auto ce_round = [&](Gpu& a, int k, size_t nbytes, int C) {
      int par = k & 1;
      size_t cb = nbytes / C;
      CK(cudaEventRecord(a.ev_fork, a.s));          // stream 2 starts after the previous round's epoch bump
      CK(cudaStreamWaitEvent(a.s2, a.ev_fork));
      for (int i = 0; i < C; i++) {
        CK(cudaMemcpyAsync((char*)host[2 * a.id + par] + i * cb, (char*)a.x + i * cb, cb, cudaMemcpyDeviceToHost, a.s));
        chunk_publish_k<<<1, 1, 0, a.s>>>(a.fl[par] + i, a.pctr);
        chunk_wait_k<<<1, 1, 0, a.s2>>>(a.pfl[par] + i, a.pctr, a.timeouts);
        CK(cudaMemcpyAsync((char*)a.tmp + i * cb, (char*)host[2 * (1 - a.id) + par] + i * cb, cb, cudaMemcpyHostToDevice, a.s2));
      }
      CK(cudaEventRecord(a.ev_join, a.s2));
      CK(cudaStreamWaitEvent(a.s, a.ev_join));
      sum_k<<<8, 512, 0, a.s>>>(a.x, a.tmp, a.out, nbytes / 8);
      bump_k<<<1, 1, 0, a.s>>>(a.pctr);
    };
    for (size_t B : sizes)
      for (int frac : {1, 2})                        // 2: half the bytes (an 8-bit payload for BF16 data)
        for (int C : {1, 2, 4, 8, 16, 32}) {
          size_t nbytes = B / frac;
          if (nbytes / C < 16384 && C > 1) continue;
          char nm[64];
          snprintf(nm, 64, "%s_c%d", frac == 2 ? "copy_engine_half_bytes" : "copy_engine", C);
          line("exchange", nm, B, time_both([&](Gpu& a, int k) { ce_round(a, k, nbytes, C); }));
          both(g, [&](Gpu& a) {
            for (int v = 0; v < 40; v++) {
              u64 sa = 5000 + 2 * v + a.id, sb = 5000 + 2 * v + (1 - a.id);
              fill_k<<<64, 256, 0, a.s>>>(a.x, nbytes / 8, sa);
              ce_round(a, v, nbytes, C);
              check_k<<<64, 256, 0, a.s>>>(a.out, nbytes / 8, sa, sb, a.mism);
            }
          });
        }
    sizes.clear();
  }
  if (duplex) {
    // Can one GPU upload and download at the same time (two streams)? And both GPUs at once (4 transfers)?
    // "up" and "down" alone are the references; a full-duplex path makes updown take as long as one of them.
    for (size_t B : sizes) {
      size_t n = B / 8;
      auto mc_up = [&](Gpu& a) { CK(cudaMemcpyAsync(host[2 * a.id], a.x, B, cudaMemcpyDeviceToHost, a.s)); };
      auto mc_dn = [&](Gpu& a) { CK(cudaMemcpyAsync(a.out, host[2 * a.id + 1], B, cudaMemcpyHostToDevice, a.s2)); };
      auto k_up = [&](Gpu& a) { copy_k<<<8, 512, 0, a.s>>>(a.x, a.h[0], n); };
      auto k_dn = [&](Gpu& a) { copy_k<<<8, 512, 0, a.s2>>>(a.h[1], a.out, n); };
      auto run = [&](const char* test, const char* var, bool two, auto f) {
        std::vector<double> v;
        for (int rep = 0; rep < REP; rep++) {
          double t = 0;
          if (two) t = both(g, [&](Gpu& a) { for (int k = 0; k < K; k++) f(a); CK(cudaStreamSynchronize(a.s2)); });
          else {
            CK(cudaSetDevice(0));
            double t0 = now_us();
            for (int k = 0; k < K; k++) f(g[0]);
            CK(cudaStreamSynchronize(g[0].s)); CK(cudaStreamSynchronize(g[0].s2));
            t = now_us() - t0;
          }
          v.push_back(t / K);
        }
        line(test, var, B, median(v));
      };
      run("duplex_memcpy", "up_gpu0", false, [&](Gpu& a) { mc_up(a); });
      run("duplex_memcpy", "down_gpu0", false, [&](Gpu& a) { mc_dn(a); });
      run("duplex_memcpy", "updown_gpu0", false, [&](Gpu& a) { mc_up(a); mc_dn(a); });
      run("duplex_memcpy", "updown_both", true, [&](Gpu& a) { mc_up(a); mc_dn(a); });
      run("duplex_kernel", "up_gpu0", false, [&](Gpu& a) { k_up(a); });
      run("duplex_kernel", "down_gpu0", false, [&](Gpu& a) { k_dn(a); });
      run("duplex_kernel", "updown_gpu0", false, [&](Gpu& a) { k_up(a); k_dn(a); });
      run("duplex_kernel", "updown_both", true, [&](Gpu& a) { k_up(a); k_dn(a); });
      run("duplex_mixed", "kernel_up+memcpy_down_gpu0", false, [&](Gpu& a) { k_up(a); mc_dn(a); });
    }
    return 0;
  }
  if (pipe_sweep) {
    for (size_t B : sizes)
      for (int nb : {1, 2, 4, 8, 16})
        for (size_t chunk : {(size_t)8192, (size_t)32768, (size_t)131072})
          if (chunk * 2 <= B || chunk == 8192) pipelined(B, nb, 512, chunk, 1);
    sizes.clear();
  }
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
    if (!sweep) {
      pipelined(B, pnb, pth, pchunk, 1);
      pipelined(B, pnb, pth, pchunk, 2);
    }
  }
  for (int r = 0; r < 2; r++) {
    u64 c[4];
    CK(cudaSetDevice(r));
    CK(cudaMemcpy(c, g[r].ctr, 32, cudaMemcpyDeviceToHost));
    fprintf(stderr, "gpu%d: %llu direct + %llu pipelined exchange rounds, %llu flag timeouts, %llu wrong words in the checked rounds\n",
            r, c[0], c[2], c[1], c[3]);
    if (c[1] || c[3]) return 2;
  }
  return 0;
}
