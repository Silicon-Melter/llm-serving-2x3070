"""vLLM general plugin for the 2 x RTX 3070 study (H6). vLLM loads it in every process (API server, engine core,
each tensor-parallel worker). It does nothing unless an environment variable switches a part on, so the same
environment serves the unchanged baseline:

  VLLM_SM86_OPS=<path to libscaled_mm_sm86.so>   INT8 GEMM (W8A8 checkpoints) with tiles that fit sm_86's shared
                                                 memory (kernels/scaled_mm_sm86.cu). Bit-identical results.

  VLLM_SM86_AR_SIM=fp8_sym | fp8_asym            Quality emulation only, no speed-up: what the model would compute if
                                                 the tensor-parallel all-reduce carried FP8 E4M3 values with one scale
                                                 per row instead of BF16 (half the PCIe bytes). fp8_sym: both ranks
                                                 add Q(x0) + Q(x1); fp8_asym: each rank adds its own exact partial sum
                                                 and Q(the other's). The all-reduce itself still runs on NCCL.

When a part is on, the plugin also sets VLLM_DISABLE_COMPILE_CACHE=1 in that process. vLLM stores each rank's compiled
graph under ~/.cache/vllm/torch_compile_cache and its key does not know about this plugin, so a cached graph from an
unpatched run would be loaded and would still call vLLM's own op (run m6a-sm86-c1804d4: the plugin logged that it was
on and the server ran the old kernels, "Directly load AOT compilation from path ...").
"""
import logging
import os

logger = logging.getLogger("vllm.sm86")


def wrap_scaled_mm(orig, sm86_op, torch):
    """vllm._custom_ops.cutlass_scaled_mm with the INT8 / BF16 / no-bias case sent to `sm86_op`; every other call
    (FP8 inputs, a bias, FP16 output, shapes CUTLASS cannot take) goes to vLLM's own function unchanged."""
    def cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
        if (bias is not None or out_dtype is not torch.bfloat16 or a.dtype != torch.int8 or b.dtype != torch.int8
                or b.shape[0] % 16 or b.shape[1] % 16):
            return orig(a, b, scale_a, scale_b, out_dtype, bias)
        target_shape = (*a.shape[:-1], b.shape[1])
        a = a.view(-1, a.shape[-1])
        out = torch.empty((a.shape[0], b.shape[1]), dtype=out_dtype, device=a.device)
        sm86_op(out, a, b, scale_a, scale_b)
        return out.view(*target_shape)
    cutlass_scaled_mm.sm86 = True
    return cutlass_scaled_mm


def fp8_roundtrip(x, torch):
    """What an FP8 E4M3 payload with one scale per row delivers for x (the row's largest magnitude maps to 448, the
    largest E4M3 value). Returned in float32."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) / 448.0
    return (xf / scale).to(torch.float8_e4m3fn).float() * scale


def wrap_all_reduce_sim(orig, mode, torch):
    """CudaCommunicator.all_reduce with the partial sums passed through fp8_roundtrip (2-D floating tensors only)."""
    if mode not in ("fp8_sym", "fp8_asym"):
        raise ValueError(f"VLLM_SM86_AR_SIM must be fp8_sym or fp8_asym, not {mode!r}")

    def all_reduce(self, input_):
        if input_.dim() != 2 or input_.dtype not in (torch.bfloat16, torch.float16):
            return orig(self, input_)
        q = fp8_roundtrip(input_, torch)
        out = orig(self, q.to(input_.dtype))               # Q(x0) + Q(x1)
        if mode == "fp8_asym":                             # - Q(mine) + mine
            out = (out.float() - q + input_.float()).to(input_.dtype)
        return out
    all_reduce.sm86_sim = mode
    return all_reduce


def switch_on(ops, sm86_op, torch, environ):
    """Patch vLLM's function and keep vLLM from loading a compiled graph that was traced without the patch."""
    ops.cutlass_scaled_mm = wrap_scaled_mm(ops.cutlass_scaled_mm, sm86_op, torch)
    environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"


def register():
    sim = os.environ.get("VLLM_SM86_AR_SIM")
    if sim:
        import torch
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
        if not getattr(CudaCommunicator.all_reduce, "sm86_sim", None):
            CudaCommunicator.all_reduce = wrap_all_reduce_sim(CudaCommunicator.all_reduce, sim, torch)
            logger.warning("sm86 plugin: all-reduce quality emulation %s (no speed-up)", sim)
    lib = os.environ.get("VLLM_SM86_OPS")
    if not lib:
        return
    import torch
    from vllm import _custom_ops as ops
    if getattr(ops.cutlass_scaled_mm, "sm86", False):       # plugins can be loaded more than once per process
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 6):
        logger.warning("VLLM_SM86_OPS is set but GPU 0 is not sm_86: keeping vLLM's INT8 GEMM")
        return
    torch.ops.load_library(lib)
    switch_on(ops, torch.ops.sm86.cutlass_scaled_mm, torch, os.environ)
    logger.warning("sm86 plugin: INT8 scaled GEMM uses %s; compile cache off for this process", lib)   # warning: visible in the server log
