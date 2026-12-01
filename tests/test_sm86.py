"""Tests for the H6 kernel work that run without a GPU: the GEMM benchmark's arithmetic, the vLLM plugin's routing,
and the build command. The kernels themselves are checked on the GPUs by the benchmarks (bit-for-bit comparison
against vLLM's kernel in scripts/14, checked rounds in kernels/pcie_bench.cu)."""
import importlib.util
import os
import pathlib
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gb = _load("gb", "scripts/14_int8_gemm_bench.py")
plugin = _load("vllm_sm86", "plugins/vllm_sm86/vllm_sm86/__init__.py")


def test_shapes_are_one_rank_of_qwen3_8b():
    """Per rank of TP=2: QKV half of (4096 + 1024 + 1024) outputs, O half of the inputs, gate+up half of 2 x 12288
    outputs, down half of the inputs. 36 layers hold half of the model's 6.95 G linear weights."""
    assert gb.SHAPES == {"qkv": (4096, 3072), "o": (2048, 4096), "gate_up": (4096, 12288), "down": (6144, 4096)}
    per_layer = sum(k * n for k, n in gb.SHAPES.values())
    assert per_layer == (2 * 4096 * 4096 + 2 * 4096 * 1024 + 3 * 4096 * 12288) // 2
    assert 36 * per_layer == pytest.approx(3.47e9, rel=0.005)


def test_per_model_scales_layers_and_gives_rates_and_the_bound():
    one = {"x": (1000, 1000)}                                   # 1 MB of weights per layer, 36 MB per model
    r = gb.per_model(ms_per_graph=2.0, layers=4, rows=10, shapes=one)
    assert r["ms"] == pytest.approx(18.0)                       # 4 layers took 2 ms -> 36 layers take 18 ms
    assert r["weights_gb_s"] == pytest.approx(36e6 / 18e-3 / 1e9)
    assert r["tops"] == pytest.approx(2 * 10 * 36e6 / 18e-3 / 1e12)
    assert r["bound_ms"] == pytest.approx(36e6 / 448e9 * 1e3)   # few rows: memory-bound
    many = gb.per_model(2.0, 4, 100_000, one)
    assert many["bound_ms"] == pytest.approx(2 * 100_000 * 36e6 / 162.6e12 * 1e3)   # many rows: compute-bound


def test_best_table_picks_the_fastest_kernel_per_shape_and_skips_ones_that_do_not_fit():
    row = lambda q, o, g, d: {"qkv": {"ms": q}, "o": {"ms": o}, "gate_up": {"ms": g}, "down": {"ms": d}}  # noqa: E731
    rows = {"shipped": row(2.0, 1.5, 6.0, 3.0), "v4": row(1.5, 1.6, 5.0, 3.5),
            "v9": {"qkv": {"error": "needs 122880 bytes"}, "o": {"ms": 1.0}, "gate_up": {"error": "x"}, "down": {"ms": 2.5}}}
    b = gb.best_table(rows)
    assert b["pick"] == {"qkv": "v4", "o": "v9", "gate_up": "v4", "down": "v9"}
    assert b["baseline_ms"] == pytest.approx(12.5) and b["best_ms"] == pytest.approx(10.0)
    assert b["gain"] == pytest.approx(0.25)


class _T:                                                       # the few tensor features wrap_scaled_mm touches
    def __init__(self, shape, dtype, device="cuda:0"):
        self.shape, self.dtype, self.device = tuple(shape), dtype, device

    def view(self, *shape):
        if shape[0] == -1:
            n = 1
            for d in self.shape[:-1]:
                n *= d
            shape = (n, shape[1])
        return _T(shape, self.dtype, self.device)


def _fake_torch():
    t = types.SimpleNamespace(bfloat16="bf16", float16="fp16", int8="i8", float8="fp8")
    t.empty = lambda shape, dtype, device: _T(shape, dtype, device)
    return t


def test_plugin_routes_only_int8_bf16_no_bias_calls_to_the_sm86_op():
    torch, calls = _fake_torch(), []
    orig = lambda a, b, sa, sb, out_dtype, bias=None: ("orig", out_dtype, bias)                      # noqa: E731
    f = plugin.wrap_scaled_mm(orig, lambda out, a, b, sa, sb: calls.append((out.shape, a.shape, b.shape)), torch)
    a, b = _T((2, 3, 4096), torch.int8), _T((4096, 3072), torch.int8)
    out = f(a, b, "sa", "sb", torch.bfloat16)
    assert calls == [((6, 3072), (6, 4096), (4096, 3072))]     # leading dimensions flattened for the op
    assert out.shape == (2, 3, 3072) and out.dtype == torch.bfloat16                                   # and restored
    assert f(a, b, "sa", "sb", torch.bfloat16, bias="b") == ("orig", torch.bfloat16, "b")              # a bias
    assert f(a, b, "sa", "sb", torch.float16) == ("orig", torch.float16, None)                         # FP16 output
    assert f(_T((6, 4096), torch.float8), b, "sa", "sb", torch.bfloat16)[0] == "orig"                  # FP8 inputs
    assert f(a, _T((4096, 3000), torch.int8), "sa", "sb", torch.bfloat16)[0] == "orig"                 # N not a multiple of 16
    assert len(calls) == 1 and f.sm86 is True


def test_plugin_does_nothing_unless_switched_on(monkeypatch):
    monkeypatch.delenv("VLLM_SM86_OPS", raising=False)
    before = set(sys.modules)
    assert plugin.register() is None
    assert not {"torch", "vllm"} & (set(sys.modules) - before)   # not even an import


def test_build_command_puts_the_toolkit_headers_first(tmp_path):
    """16_build_sm86_ops.sh --print-cmd: nvcc's own include directory must come before the env's nvidia/cu13/include
    (needed for cublas_v2.h only; its newer crt headers break the build), and torch's stable-ABI headers need USE_CUDA."""
    bulk = tmp_path / "bulk"
    for d in ("src/vllm-0.34.0/csrc", "src/cutlass-4.7.1/include", "envs/serve-vllm/bin", "cuda/bin"):
        (bulk / d).mkdir(parents=True)
    py = bulk / "envs/serve-vllm/bin/python"
    py.write_text(f"#!/bin/sh\necho {bulk}/site/torch\n"); py.chmod(0o755)
    r = subprocess.run(["bash", str(ROOT / "scripts/16_build_sm86_ops.sh"), "--print-cmd"], capture_output=True, text=True,
                       env={**os.environ, "BULK": str(bulk), "CUDA": str(bulk / "cuda")})
    assert r.returncode == 0, r.stderr
    cmd = r.stdout.split()
    inc = [w[2:] for w in cmd if w.startswith("-I")]
    assert inc[0] == f"{bulk}/cuda/include" and inc.index(f"{bulk}/site/torch/../nvidia/cu13/include") > 0
    assert f"{bulk}/src/vllm-0.34.0/csrc" in inc and f"{bulk}/src/cutlass-4.7.1/include" in inc
    assert cmd[0] == f"{bulk}/cuda/bin/nvcc" and "-DUSE_CUDA" in cmd and "-arch=sm_86" in cmd and "-shared" in cmd
    assert cmd[cmd.index("-o") + 1] == f"{bulk}/build/libscaled_mm_sm86.so"
    assert any(w.endswith("kernels/scaled_mm_sm86.cu") for w in cmd)


def test_sm86_kernels_do_not_share_symbols_with_vllm():
    """The kernel wrapper type must be this file's own: with vLLM's enable_sm80_to_sm89, a tile shape that vLLM also
    compiles gets the same symbols in both libraries, and the second one to launch fails with "Error Internal"."""
    src = (ROOT / "kernels/scaled_mm_sm86.cu").read_text()
    code = "\n".join(line.split("//")[0] for line in src.splitlines())
    assert "cutlass_2x_gemm<cutlass::arch::Sm80, sm86_only," in code and "enable_sm80_to_sm89" not in code


def test_switching_the_plugin_on_also_turns_the_compile_cache_off():
    """Run m6a-sm86-c1804d4: the plugin patched the function, vLLM then loaded its cached compiled graph (traced
    without the patch) and served with the old kernels. A patched process must compile afresh."""
    torch, env = _fake_torch(), {}
    ops = types.SimpleNamespace(cutlass_scaled_mm=lambda *a, **k: "orig")
    plugin.switch_on(ops, lambda *a: None, torch, env)
    assert ops.cutlass_scaled_mm.sm86 is True and env == {"VLLM_DISABLE_COMPILE_CACHE": "1"}


ENV_PY = "/media/earth/SSD2/llm-serving/envs/serve-vllm/bin/python"


def test_fp8_all_reduce_emulation_values():
    """The emulation's arithmetic on the CPU with the env's real torch (hand-computed E4M3 values: 3 mantissa bits,
    so 300 -> 288, 17.3 -> 18, 1.19 -> 1.25, -3.3 -> -3.25; 0.0009 is under half the smallest step and becomes 0).
    A fake NCCL all-reduce returns twice its input, i.e. two ranks with equal partial sums."""
    if not os.path.exists(ENV_PY):
        pytest.skip(f"serving env not found at {ENV_PY}")
    code = f'''
import importlib.util, torch
spec = importlib.util.spec_from_file_location("p", {str(ROOT / "plugins/vllm_sm86/vllm_sm86/__init__.py")!r})
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
x = torch.tensor([[448., 300., 17.3, 1.19, -3.3, 0.0009], [224., 150., 8.65, 0.595, -1.65, 0.00045]]).to(torch.bfloat16)
q = p.fp8_roundtrip(x, torch)
want = torch.tensor([[448., 288., 18., 1.25, -3.25, 0.]])
assert torch.equal(q[0:1], want), q
assert torch.equal(q[1:2], want / 2), q                       # one scale per row: half the row, half the values
small = torch.tensor([[448., 300.], [1.19, 0.0009]]).to(torch.bfloat16)   # a row of small values gets its own scale:
qs = p.fp8_roundtrip(small, torch)                            # 0.0009 / (1.19 / 448) = 0.339, which E4M3 keeps
assert abs(float(qs[1, 1]) - 0.0009) < 0.0001, qs             # (with one scale for the tensor it would become 0)
orig = lambda self, t: t * 2
sym = p.wrap_all_reduce_sim(orig, "fp8_sym", torch)(None, x)
asym = p.wrap_all_reduce_sim(orig, "fp8_asym", torch)(None, x)
assert sym.dtype == torch.bfloat16 and torch.equal(sym[0:1].float(), 2 * want)                    # Q + Q
assert torch.allclose(asym[0:1].float(), want + x[0:1].float(), rtol=2**-7)                         # Q + exact
assert not torch.equal(sym, asym)
ids = torch.tensor([[300, 7]])                                # integer and non-2-D tensors go to NCCL untouched
assert torch.equal(p.wrap_all_reduce_sim(orig, "fp8_sym", torch)(None, ids), ids * 2)        # (rounded: 7 -> 6)
v = torch.tensor([300., 17.3, 1.19], dtype=torch.bfloat16)
assert torch.equal(p.wrap_all_reduce_sim(orig, "fp8_sym", torch)(None, v), v * 2)
assert not torch.equal(p.wrap_all_reduce_sim(orig, "fp8_sym", torch)(None, v.view(1, 3)), v.view(1, 3) * 2)
try:
    p.wrap_all_reduce_sim(orig, "int8", torch)
    raise SystemExit("an unknown mode was accepted")
except ValueError:
    pass
print("ok")
'''
    r = subprocess.run([ENV_PY, "-c", code], capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stdout[-400:] + r.stderr[-800:]


def test_exchange_all_reduce_takes_only_what_the_kernel_supports():
    """2-D contiguous BF16 of a 2-rank group goes to the exchange op (initialised once, with this rank and the shared
    file); everything else stays on NCCL."""
    torch, calls = _fake_torch(), []
    torch.empty_like = lambda t: _T(t.shape, t.dtype)
    xchg = types.SimpleNamespace(init=lambda *a: calls.append(("init",) + a),
                                 all_reduce=lambda inp, out: calls.append(("ar", inp.shape, out.shape)))
    exits = []
    f = plugin.wrap_all_reduce_xchg(lambda self, t: "nccl", xchg, torch, "/dev/shm/sm86-xchg-1",
                                    at_exit=lambda fn, *a: exits.append((fn, a)))

    def t(shape, dtype=torch.bfloat16, contiguous=True):
        x = _T(shape, dtype); x.dim = lambda: len(shape); x.is_contiguous = lambda: contiguous
        return x
    comm = types.SimpleNamespace(world_size=2, rank=1)
    out = f(comm, t((61, 4096)))
    assert out.shape == (61, 4096) and out.dtype == torch.bfloat16
    f(comm, t((2048, 4096)))
    assert calls == [("init", "/dev/shm/sm86-xchg-1", 1, plugin.XCHG_MAX_ROWS, plugin.XCHG_MAX_COLS),
                     ("ar", (61, 4096), (61, 4096)), ("ar", (2048, 4096), (2048, 4096))]            # one init only
    assert exits == [(plugin._unlink, ("/dev/shm/sm86-xchg-1",))]              # the shared file goes at exit
    n = len(calls)
    assert f(comm, t((61, 4096), torch.float16)) == "nccl"                    # another dtype
    assert f(comm, t((61, 4096), contiguous=False)) == "nccl"
    assert f(comm, t((4096,))) == "nccl" and f(comm, t((2, 3, 4096))) == "nccl"   # not 2-D
    assert f(comm, t((0, 4096))) == "nccl" and f(comm, t((plugin.XCHG_MAX_ROWS + 1, 4096))) == "nccl"
    assert f(comm, t((61, 4100))) == "nccl" and f(comm, t((61, 16))) == "nccl"    # columns: multiple of 8, at least 32
    assert f(comm, t((61, plugin.XCHG_MAX_COLS + 8))) == "nccl"
    assert f(types.SimpleNamespace(world_size=4, rank=1), t((61, 4096))) == "nccl"   # more than 2 ranks
    assert len(calls) == n and f.sm86_xchg is True


def test_stale_exchange_files_are_those_of_dead_engine_processes():
    names = ["sm86-xchg-100", "sm86-xchg-200", "sm86-xchg-check-300", "nccl-abc", "sm86-xchg-", "sm86-xchg-12x"]
    assert plugin.stale_shm_files(names, alive=lambda pid: pid == 100) == ["sm86-xchg-200"]


def test_build_script_builds_the_exchange_library_by_name(tmp_path):
    bulk = tmp_path / "bulk"
    for d in ("src/vllm-0.34.0/csrc", "src/cutlass-4.7.1/include", "envs/serve-vllm/bin", "cuda/bin"):
        (bulk / d).mkdir(parents=True)
    py = bulk / "envs/serve-vllm/bin/python"
    py.write_text(f"#!/bin/sh\necho {bulk}/site/torch\n"); py.chmod(0o755)
    r = subprocess.run(["bash", str(ROOT / "scripts/16_build_sm86_ops.sh"), "--print-cmd"], capture_output=True, text=True,
                       env={**os.environ, "BULK": str(bulk), "CUDA": str(bulk / "cuda"), "NAME": "xchg"})
    cmd = r.stdout.split()
    assert r.returncode == 0 and cmd[cmd.index("-o") + 1] == f"{bulk}/build/libxchg_sm86.so"
    assert any(w.endswith("kernels/xchg_sm86.cu") for w in cmd) and not any("scaled_mm" in w for w in cmd)


def test_exchange_kernel_arithmetic_is_the_emulated_one():
    """Two bit-level details found by 17_xchg_check.py on the GPUs: the scale is the row maximum times float(1/448)
    (torch on the GPU computes `/ 448.0` that way; a true division moved 0.6 % of the codes), and decode-and-add must
    not be contracted into a fused multiply-add (0.13 % of the sums differed by one unit)."""
    code = "\n".join(line.split("//")[0] for line in (ROOT / "kernels/xchg_sm86.cu").read_text().splitlines())
    assert "fmaxf(red[0], 1e-30f) * (1.0f / 448.0f)" in code and "1e-30f) / 448.0f" not in code
    assert "__fadd_rn(__bfloat162float(xr[w * 8 + j]), __fmul_rn(dec_e4m3(" in code
    assert "__fmul_rn(dec_e4m3(enc_e4m3(" in code
    src = (ROOT / "plugins/vllm_sm86/vllm_sm86/__init__.py").read_text()
    assert ".clamp_min(1e-30) * (1.0 / 448.0)" in src
