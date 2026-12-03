"""Tests for scripts/11_trace_breakdown.py on a synthetic Chrome trace."""
import gzip
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tb", ROOT / "scripts/11_trace_breakdown.py")
tb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tb)


@pytest.mark.parametrize("name,cls", [
    ("ncclDevKernel_AllReduce_Sum_bf16_RING_LL(ncclDevKernelArgsStorage<4096ul>)", "allreduce"),
    ("void marlin::Marlin<(vllm::ScalarTypeId)5, 256, 4, 8, 4, 8>(...)", "gemm"),
    ("ampere_fp16_s16816gemm_fp16_128x128_ldg8_f2f_stages_32x5_tn", "gemm"),
    ("void flash::flash_fwd_splitkv_kernel<...>", "attention"),
    ("triton_red_fused_add_rms_norm_0", "other"),
    # real names from the h3b-18e63e5 traces: FlashAttention carries cutlass:: template arguments, and Inductor names
    # its fused RMSNorm / SiLU kernels after the GEMM they feed
    ("void flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::half_t, "
     "Flash_kernel_traits<128, 64, 64, 4, cutlass::half_t> >, false, true, false, false, true, false, false, false>"
     "(Flash_fwd_params)", "attention"),
    ("triton_red_fused_fused_add_rms_norm_marlin_gemm_2", "other"),
    ("triton_poi_fused_marlin_gemm_mul_silu_slice_1", "other"),
    ("triton_tem_fused_mm_0", "gemm"),                           # an Inductor GEMM template is a GEMM
])
def test_classify(name, cls):
    assert tb.classify(name) == cls


def test_breakdown_shares_and_idle(tmp_path):
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    events = [k("marlin_gemm", 0, 40), k("ncclDevKernel_AllReduce", 40, 20), k("flash_attn", 60, 10),
              k("rms_norm", 70, 10), k("marlin_gemm", 90, 10),  # gap 80-90 = idle
              {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "ts": 0, "dur": 100}]  # CPU events ignored
    p = tmp_path / "rank0.pt.trace.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump({"traceEvents": events}, f)
    b = tb.breakdown(tb.load_events(str(p)))
    assert b["window_ms"] == pytest.approx(0.1)
    assert b["allreduce_share"] == pytest.approx(0.2) and b["gemm_share"] == pytest.approx(0.5)
    assert b["attention_share"] == pytest.approx(0.1) and b["other_share"] == pytest.approx(0.1)
    assert b["idle_share"] == pytest.approx(0.1)


def test_overlapping_kernels_are_not_double_counted():
    assert tb.union_length([(0, 10), (5, 15), (20, 30)]) == 25


def test_decode_only_leaves_out_prefill_windows():
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    prefill = [k("marlin_gemm", 85_000, 5_000), k("ncclDevKernel_AllReduce", 90_000, 500)]     # long all-reduce
    decode = [k("marlin_gemm", 200_000 + i * 1000, 800) for i in range(50)] + \
             [k("ncclDevKernel_AllReduce", 200_800 + i * 1000, 100 - 89) for i in range(50)] + \
             [k("ncclDevKernel_AllGather", 200_811 + i * 1000, 5) for i in range(50)]
    ev = prefill + decode
    w = tb.prefill_windows(ev)
    assert len(w) == 1 and w[0][0] < 85_000 and 90_500 < w[0][1] < 200_000
    b = tb.breakdown(ev, exclude=w)
    assert b["steps"] == 50 and b["gemm_ms"] == pytest.approx(40.0) and b["allreduce_ms"] == pytest.approx(50 * (0.011 + 0.005))  # all-gather is NCCL traffic too
    assert b["window_ms"] == pytest.approx((249_816 - 200_000) / 1e3, rel=1e-3)


def test_steps_split_into_decode_and_prefill_by_all_reduce_size():
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    ev, t = [k("ncclDevKernel_AllGather", 0, 10)], 10
    for i in range(4):                       # 3 decode steps (100 us all-reduces), then 1 prefill step (2 ms)
        ar = 2_000 if i == 3 else 100
        ev += [k("marlin_gemm", t, 600), k("ncclDevKernel_AllReduce", t + 600, ar),
               k("flash_fwd_splitkv_kernel", t + 600 + ar, 200), k("ncclDevKernel_AllGather", t + 800 + ar, 100)]
        t += 900 + ar
    r = tb.step_breakdown(ev)
    assert r["decode"]["steps"] == 3 and r["prefill"]["steps"] == 1
    assert r["decode"]["mean_step_ms"] == pytest.approx(1.0)                       # 600 + 100 + 200 + 100 us
    assert r["decode"]["allreduce_share"] == pytest.approx(0.2)                    # all-reduce + all-gather
    assert r["decode"]["gemm_share"] == pytest.approx(0.6) and r["decode"]["attention_share"] == pytest.approx(0.2)
    assert r["prefill"]["allreduce_share"] == pytest.approx(2_100 / 2_900)


def _steps_trace():
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    ev, t = [k("ncclDevKernel_AllGather", 0, 10)], 10
    for i in range(4):                       # 3 decode steps, then 1 prefill step; each starts with 50 us of nothing
        ar = 2_000 if i == 3 else 100
        ev += [k("cutlass_int8_gemm<variant A>", t + 50, 300), k("cutlass_int8_gemm<variant B>", t + 350, 250),
               k("ncclDevKernel_AllReduce", t + 600, ar), k("flashinfer_decode", t + 600 + ar, 200),
               k("ncclDevKernel_AllGather", t + 800 + ar, 100)]
        t += 900 + ar
    return ev


def test_steps_report_the_time_no_kernel_runs():
    r = tb.step_breakdown(_steps_trace())
    assert r["decode"]["idle_share"] == pytest.approx(50 / 1000)       # 50 us idle in each 1,000 us decode step
    assert r["prefill"]["idle_share"] == pytest.approx(50 / 2900)


def test_top_kernels_per_kind_of_step_add_up_template_variants():
    top = tb.top_kernels(_steps_trace(), n=2, width=17)                # 17 characters: both GEMM variants share a name
    name, ms, calls, share = top["decode"][0]
    assert name == "cutlass_int8_gemm" and ms == pytest.approx(0.55) and calls == pytest.approx(2)
    assert share == pytest.approx(0.55)
    assert len(top["decode"]) == 2 and top["decode"][1][1] == pytest.approx(0.2)            # n=2, largest first
    rest = tb.top_kernels(_steps_trace(), n=9, width=17)["decode"][1:]                      # the two 200 us classes
    assert sorted(r[0] for r in rest) == ["flashinfer_decode", "ncclDevKernel_All"]
    assert top["prefill"][0][0] == "ncclDevKernel_All" and top["prefill"][0][1] == pytest.approx(2.1)
    assert top["prefill"][0][2] == pytest.approx(2)                    # the all-reduce and the all-gather


def test_cli_reads_a_folder_again_after_writing_its_own_output_there(tmp_path):
    """10_profile_tp.sh writes breakdown.json next to the traces; a second run on the folder must not try to read it
    as a trace (it did: KeyError 'traceEvents')."""
    import subprocess
    import sys
    with gzip.open(tmp_path / "rank0.pt.trace.json.gz", "wt") as f:
        json.dump({"traceEvents": _steps_trace()}, f)
    for _ in range(2):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/11_trace_breakdown.py"), str(tmp_path), "--by-step",
                            "--top", "3", "--json", str(tmp_path / "breakdown.json")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    b = json.loads((tmp_path / "breakdown.json").read_text())
    assert list(b) == ["rank0.pt.trace.json.gz"] and len(b["rank0.pt.trace.json.gz"]["top_kernels"]["decode"]) == 3


def test_exchange_kernels_count_as_all_reduce_and_split_steps_like_nccl():
    """With the FP8 exchange (kernels/xchg_sm86.cu) there are no NCCL AllReduce kernels: its encode / wait / decode
    kernels are the all-reduce, and prefill steps are told from decode steps by their duration as before."""
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    assert tb.classify("xchg_enc_k(__nv_bfloat16 const*, int, unsigned char*)") == "allreduce"
    assert tb.classify("xchg_wait_k(unsigned long long volatile*)") == "allreduce"
    assert tb.classify("xchg_dec_add_k(__nv_bfloat16 const*)") == "allreduce"
    ev, t = [k("ncclDevKernel_AllGather", 0, 10)], 10
    for i in range(3):                       # 2 decode steps (20 us exchange kernels), then 1 prefill (300 us each:
        d = 300 if i == 2 else 20            # 605 us per call, although no single kernel reaches 500 us)
        ev += [k("cutlass_int8_gemm", t, 500), k("xchg_enc_k", t + 500, d), k("xchg_wait_k", t + 500 + d, 5),
               k("xchg_dec_add_k", t + 505 + d, d), k("ncclDevKernel_AllGather", t + 505 + 2 * d, 95)]
        t += 600 + 2 * d
    r = tb.step_breakdown(ev)
    assert r["decode"]["steps"] == 2 and r["prefill"]["steps"] == 1
    assert r["decode"]["allreduce_share"] == pytest.approx((45 + 95) / 640)       # exchange + logits all-gather
    assert r["prefill"]["allreduce_share"] == pytest.approx((605 + 95) / 1200)
    assert tb.all_reduce_calls(ev[1:6]) == [45]                                    # first step: 20 + 5 + 20


def test_the_16_byte_exchange_kernels_split_steps_the_same_way():
    """H7's xchg_enc16_k / xchg_dec_add16_k replace xchg_enc_k / xchg_dec_add_k for most shapes (profile h7p-1544c53
    first called every step decode: the call sizes were not summed). One call = encode + wait + decode, whichever
    encode and decode kernels ran; the vocab-parallel argmax keeps a small logits all-gather per step."""
    k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}  # noqa: E731
    assert tb.classify("xchg_enc16_k(__nv_bfloat16 const*, int)") == "allreduce"
    assert tb.classify("xchg_dec_add16_k(__nv_bfloat16 const*)") == "allreduce"
    ev, t = [k("ncclDevKernel_AllGather", 0, 10)], 10
    for i in range(3):
        d = 300 if i == 2 else 20
        ev += [k("cutlass_int8_gemm", t, 500), k("xchg_enc16_k", t + 500, d), k("xchg_wait_k", t + 500 + d, 5),
               k("xchg_dec_add16_k", t + 505 + d, d), k("ncclDevKernel_AllGather", t + 505 + 2 * d, 15)]
        t += 520 + 2 * d
    r = tb.step_breakdown(ev)
    assert r["decode"]["steps"] == 2 and r["prefill"]["steps"] == 1
    assert tb.all_reduce_calls(ev[1:6]) == [45]
    mixed = [k("xchg_enc_k", 0, 20), k("xchg_wait_k", 20, 5), k("xchg_dec_add16_k", 25, 20)]   # fallback encode
    assert tb.all_reduce_calls(mixed) == [45]
