"""H6: time the INT8 GEMMs of one engine step outside the server, by number of rows (tokens in the step).

One TP=2 rank of Qwen3-8B W8A8 runs 4 INT8 linears per layer. Their (K, N) on a rank are QKV (4096, 3072),
O (2048, 4096), gate+up (4096, 12288) and down (6144, 4096): 96.5 MB of INT8 weights per layer, 3.47 GB for 36 layers.
For each row count M and each kernel the script captures a CUDA graph with that GEMM for `--layers` layers (each
layer has its own weights; 96.5 MB is far more than the 4 MB L2 cache, so every call reads its weights from memory,
as in the model), replays it, and reports ms per 36 layers. Bounds on an RTX 3070: 448 GB/s -> 7.75 ms per 36 layers
for all four GEMMs; 162.6 TOPS.

  python scripts/14_int8_gemm_bench.py --gpu 1 --out results/kernels/<run>/gemm_shipped.json
  python scripts/14_int8_gemm_bench.py --gpu 1 --op-lib $BULK/build/libscaled_mm_sm86.so --variants 0 1 2 3 \
      --out results/kernels/<run>/gemm_sm86.json

Kernels: "shipped" = vLLM's torch.ops._C.cutlass_scaled_mm; with --op-lib, also every `--variants` tile shape of
torch.ops.sm86.cutlass_scaled_mm_v (kernels/scaled_mm_sm86.cu). Each variant's output is compared bit for bit with the
shipped kernel's on the same inputs; a variant that does not fit the GPU's shared memory is reported as such.
"""
import argparse
import json
import statistics
import time

SHAPES = {"qkv": (4096, 3072), "o": (2048, 4096), "gate_up": (4096, 12288), "down": (6144, 4096)}  # (K, N) per rank
MODEL_LAYERS = 36
ROWS = [1, 16, 17, 32, 33, 48, 61, 64, 65, 96, 128, 129, 192, 256, 512, 1024, 2048]
BW, PEAK = 448e9, 162.6e12


def per_model(ms_per_graph, layers, rows, shapes=SHAPES):
    """ms, GB/s and TOPS for MODEL_LAYERS layers, from the time of a graph holding `layers` layers of `shapes`."""
    ms = ms_per_graph * MODEL_LAYERS / layers
    wbytes = MODEL_LAYERS * sum(k * n for k, n in shapes.values())
    ops = 2 * rows * wbytes
    return {"ms": ms, "weights_gb_s": wbytes / (ms / 1e3) / 1e9, "tops": ops / (ms / 1e3) / 1e12,
            "bound_ms": max(wbytes / BW, ops / PEAK) * 1e3}


def best_table(rows_result, baseline="shipped"):
    """For one row count: per shape the fastest kernel, and the 36-layer total of the baseline and of the best mix.
    rows_result = {kernel: {shape: {"ms": ...} or {"error": ...}}}."""
    pick, total = {}, 0.0
    for s in SHAPES:
        ok = {k: r[s]["ms"] for k, r in rows_result.items() if "ms" in r.get(s, {})}
        pick[s] = min(ok, key=ok.get)
        total += ok[pick[s]]
    base = sum(rows_result[baseline][s]["ms"] for s in SHAPES)
    return {"pick": pick, "best_ms": total, "baseline_ms": base, "gain": base / total - 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=1); ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--rows", type=int, nargs="+", default=ROWS); ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--op-lib"); ap.add_argument("--variants", type=int, nargs="*", default=[]); ap.add_argument("--out")
    a = ap.parse_args()
    import torch
    import vllm._custom_ops  # noqa: F401  (registers torch.ops._C)

    kernels = {"shipped": lambda out, x, w, xs, ws: torch.ops._C.cutlass_scaled_mm(out, x, w, xs, ws, None)}
    if a.op_lib:
        torch.ops.load_library(a.op_lib)
        for v in a.variants:
            kernels[f"v{v}"] = lambda out, x, w, xs, ws, v=v: torch.ops.sm86.cutlass_scaled_mm_v(out, x, w, xs, ws, v)
    dev = torch.device(f"cuda:{a.gpu}")
    torch.cuda.set_device(dev)   # CUDA graphs capture on the current device: without this the graph stays empty
    g = torch.Generator(device="cpu").manual_seed(0)
    # B is column-major for CUTLASS: vLLM stores the [N, K] weight and passes its transpose, and so does this
    w = {s: [torch.randint(-127, 128, (n, k), dtype=torch.int8, generator=g).to(dev).t() for _ in range(a.layers)]
         for s, (k, n) in SHAPES.items()}
    ws = {s: torch.rand(n, 1, generator=g).to(dev) * 1e-3 for s, (k, n) in SHAPES.items()}   # per output channel
    res = {"gpu": torch.cuda.get_device_name(dev), "op_lib": a.op_lib, "layers": a.layers, "repeats": a.repeats,
           "rows": {}, "best": {}}
    for m in a.rows:
        x = {s: torch.randint(-127, 128, (m, k), dtype=torch.int8, generator=g).to(dev) for s, (k, n) in SHAPES.items()}
        xs = torch.rand(m, 1, generator=g).to(dev) * 1e-2                                     # per token
        outs = {s: torch.empty((m, n), dtype=torch.bfloat16, device=dev) for s, (k, n) in SHAPES.items()}
        ref = {}
        res["rows"][m] = {}
        for name, op in kernels.items():
            row = {}
            for s in SHAPES:
                def step():
                    for i in range(a.layers):
                        op(outs[s], x[s], w[s][i], xs, ws[s])
                try:
                    step(); torch.cuda.synchronize(dev)
                except RuntimeError as e:
                    row[s] = {"error": str(e).strip().splitlines()[-1][-160:]}
                    continue
                if name == "shipped":
                    ref[s] = outs[s].clone()
                same = bool(torch.equal(outs[s], ref[s]))    # the last layer's output, bit for bit
                t0 = time.perf_counter(); step(); torch.cuda.synchronize(dev)
                eager_ms = (time.perf_counter() - t0) * 1e3          # one un-captured pass, as a cross-check
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    step()
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize(dev)
                ts = []
                for _ in range(a.repeats):
                    t0 = time.perf_counter(); graph.replay(); torch.cuda.synchronize(dev)
                    ts.append((time.perf_counter() - t0) * 1e3)
                if statistics.median(ts) < 0.5 * eager_ms:
                    raise SystemExit(f"M={m} {name} {s}: graph replay {statistics.median(ts):.3f} ms vs {eager_ms:.3f} ms "
                                     "un-captured: the graph did not capture the GEMMs")
                row[s] = dict(per_model(statistics.median(ts), a.layers, m, {s: SHAPES[s]}), same_as_shipped=same,
                              min_ms=min(ts) * MODEL_LAYERS / a.layers, max_ms=max(ts) * MODEL_LAYERS / a.layers)
                del graph
            res["rows"][m][name] = row
        b = res["best"][m] = best_table(res["rows"][m])
        wrong = [f"{k}/{s}" for k, r in res["rows"][m].items() for s in r if r[s].get("same_as_shipped") is False]
        base = per_model(b["baseline_ms"], MODEL_LAYERS, m)
        print(f"M={m:5d}  shipped {b['baseline_ms']:7.2f} ms / 36 layers ({base['weights_gb_s']:5.1f} GB/s, {base['tops']:5.1f} TOPS)"
              f"  best {b['best_ms']:7.2f} ({b['gain']:+6.1%})  " + " ".join(f"{s}:{k}" for s, k in b["pick"].items())
              + (f"  DIFFERENT RESULTS: {wrong}" if wrong else ""), flush=True)
        if len(kernels) > 1:
            for name, row in res["rows"][m].items():
                print("        " + f"{name:8s}" + " ".join(f"{s} {row[s]['ms']:6.2f}" if "ms" in row[s] else f"{s}   n/a " for s in SHAPES), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
