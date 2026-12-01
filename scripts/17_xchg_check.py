"""H6: check and time kernels/xchg_sm86.cu with two processes, one per GPU, as vLLM's tensor-parallel workers run it.

Checks, all bit for bit on BF16 tensors of [rows, 4096]:
  1. encode_decode(x) equals the plugin's fp8_roundtrip(x) (torch's own FP8 E4M3 cast), i.e. the kernel's rounding is
     the arithmetic whose quality was measured by emulation (VLLM_SM86_AR_SIM).
  2. all_reduce(x_mine) equals x_mine + fp8_roundtrip(x_other), for several row counts, eagerly.
  3. the same inside a captured CUDA graph of 73 all-reduces (one engine step), replayed with fresh inputs.
  4. no flag wait timed out.
Timing: microseconds per all-reduce in the replayed graph at 61 rows (a decode step) and 2,112 rows (a prefill chunk),
next to NCCL on the same machine (91.8 us for 512 KB, 2,194 us for 16.8 MB; results/nccl/h6-proto).

  python scripts/17_xchg_check.py --lib $BULK/build/libxchg_sm86.so --out results/pcie/<run>/xchg_check.json
"""
import argparse
import importlib.util
import json
import multiprocessing as mp
import os
import pathlib
import statistics
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLS = 4096
ROWS = [1, 17, 61, 64, 300, 2112]
CALLS = 73          # all-reduces in one engine step of Qwen3-8B: 2 per layer + the embedding


def make(rows, seed, torch):
    """A BF16 [rows, COLS] tensor that depends only on (rows, seed): Gaussian rows of very different sizes, one 40x
    outlier column, one all-zero row and some exact zeros, so both ranks can rebuild each other's data."""
    g = torch.Generator().manual_seed(seed * 1000 + rows)
    x = torch.randn(rows, COLS, generator=g) * torch.logspace(-3, 2, rows).unsqueeze(1)
    x[:, 7] *= 40
    x[rows // 2] = 0
    x[:, 100:108] = 0
    return x.to(torch.bfloat16)


def worker(rank, lib, shm, barrier, q, repeats):
    """Runs the checks on GPU `rank`; puts its result, or its error, on q (the first run hung because a worker that
    raised left the other one waiting, and its traceback was lost)."""
    try:
        q.put(run_checks(rank, lib, shm, barrier, repeats))
    except BaseException:
        import traceback
        barrier.abort()                                         # the other rank stops waiting at the next barrier
        q.put({"rank": rank, "error": traceback.format_exc()})


def run_checks(rank, lib, shm, barrier, repeats):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
    import torch
    spec = importlib.util.spec_from_file_location("vllm_sm86", ROOT / "plugins/vllm_sm86/vllm_sm86/__init__.py")
    plugin = importlib.util.module_from_spec(spec); spec.loader.exec_module(plugin)
    torch.ops.load_library(lib)
    dev = torch.device("cuda:0")
    torch.ops.xchg.init(shm, rank, max(ROWS), COLS)
    res = {"rank": rank, "gpu": torch.cuda.get_device_name(dev), "checks": {}, "us_per_all_reduce": {}}

    def want(rows, seed_mine, seed_other):
        mine, other = make(rows, seed_mine, torch).to(dev), make(rows, seed_other, torch).to(dev)
        return mine, (mine.float() + plugin.fp8_roundtrip(other, torch)).to(torch.bfloat16)

    bad = 0                                                     # 1. the kernel's rounding = torch's FP8 cast
    for rows in ROWS:
        x = make(rows, 7 + rank, torch).to(dev); out = torch.empty_like(x)
        torch.ops.xchg.encode_decode(x, out)
        bad += int((out != plugin.fp8_roundtrip(x, torch).to(torch.bfloat16)).sum())
    res["checks"]["encode_decode_elements_different_from_torch_fp8"] = bad
    barrier.wait()
    bad = 0                                                     # 2. eager all-reduces, both ranks in the same order
    for i, rows in enumerate(ROWS * 3):
        mine, expect = want(rows, 2 * i + rank, 2 * i + 1 - rank)
        out = torch.empty_like(mine)
        torch.ops.xchg.all_reduce(mine, out)
        bad += int((out != expect).sum())
    res["checks"]["eager_elements_wrong"] = bad
    bad = 0                                                     # 3. a captured step of 73 all-reduces, replayed
    for rows in (61, 2112):
        ins = [torch.empty(rows, COLS, dtype=torch.bfloat16, device=dev) for _ in range(4)]   # 4 inputs, reused in turn
        outs = [torch.empty_like(ins[0]) for _ in range(4)]

        def step():
            for c in range(CALLS):
                torch.ops.xchg.all_reduce(ins[c % 4], outs[c % 4])
        step(); torch.cuda.synchronize()                        # warm-up (advances the epoch on both ranks)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        ts = []
        for rep in range(repeats):
            expects = []
            for k in range(4):
                mine, expect = want(rows, 100 + 8 * rep + 2 * k + rank, 100 + 8 * rep + 2 * k + 1 - rank)
                ins[k].copy_(mine); expects.append(expect)
            torch.cuda.synchronize(); barrier.wait()
            t0 = time.perf_counter(); graph.replay(); torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) / CALLS * 1e6)
            bad += sum(int((outs[k] != expects[k]).sum()) for k in range(4))
        res["us_per_all_reduce"][rows] = {"median": statistics.median(ts), "min": min(ts), "max": max(ts),
                                          "payload_bytes": rows * COLS, "bf16_bytes": 2 * rows * COLS}
        del graph
    res["checks"]["graph_elements_wrong"] = bad
    res["checks"]["flag_timeouts"] = int(torch.ops.xchg.timeouts())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True); ap.add_argument("--out"); ap.add_argument("--repeats", type=int, default=30)
    a = ap.parse_args()
    ctx = mp.get_context("spawn")
    shm = f"/dev/shm/sm86-xchg-check-{os.getpid()}"
    barrier, q = ctx.Barrier(2, timeout=300), ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, a.lib, shm, barrier, q, a.repeats)) for r in (0, 1)]
    for p in ps:
        p.start()
    try:
        res = sorted((q.get(timeout=600) for _ in ps), key=lambda r: r["rank"])
    finally:
        for p in ps:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
        if os.path.exists(shm):
            os.unlink(shm)
    for r in res:
        if "error" in r:
            print(f"rank {r['rank']} failed:\n{r['error']}")
    if any("error" in r for r in res):
        raise SystemExit(1)
    ok = all(v == 0 for r in res for v in r["checks"].values())
    for r in res:
        print(f"rank {r['rank']} ({r['gpu']}): " + ", ".join(f"{k} {v}" for k, v in r["checks"].items()))
    for rows in res[0]["us_per_all_reduce"]:
        t = max(r["us_per_all_reduce"][rows]["median"] for r in res)
        print(f"  {rows:5d} rows ({res[0]['us_per_all_reduce'][rows]['bf16_bytes'] / 1024:8.0f} KB as BF16): {t:8.1f} us per all-reduce")
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump({"lib": a.lib, "ok": ok, "ranks": res}, open(a.out, "w"), indent=1)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
