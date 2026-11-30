"""vLLM general plugin for the 2 x RTX 3070 study (H6). vLLM loads it in every process (API server, engine core,
each tensor-parallel worker). It does nothing unless an environment variable switches a part on, so the same
environment serves the unchanged baseline:

  VLLM_SM86_OPS=<path to libscaled_mm_sm86.so>   INT8 GEMM (W8A8 checkpoints) with tiles that fit sm_86's shared
                                                 memory (kernels/scaled_mm_sm86.cu). Bit-identical results.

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


def switch_on(ops, sm86_op, torch, environ):
    """Patch vLLM's function and keep vLLM from loading a compiled graph that was traced without the patch."""
    ops.cutlass_scaled_mm = wrap_scaled_mm(ops.cutlass_scaled_mm, sm86_op, torch)
    environ["VLLM_DISABLE_COMPILE_CACHE"] = "1"


def register():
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
