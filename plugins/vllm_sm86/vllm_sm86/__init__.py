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

  VLLM_SM86_XCHG=<path to libxchg_sm86.so>       The real thing for 2 tensor-parallel ranks without P2P: the all-reduce
                                                 sends FP8 codes through shared host memory (kernels/xchg_sm86.cu),
                                                 the fp8_asym arithmetic above, about half of NCCL's time. Lossy.

When a part is on, the plugin also sets VLLM_DISABLE_COMPILE_CACHE=1 in that process. vLLM stores each rank's compiled
graph under ~/.cache/vllm/torch_compile_cache and its key does not know about this plugin, so a cached graph from an
unpatched run would be loaded and would still call vLLM's own op (run m6a-sm86-c1804d4: the plugin logged that it was
on and the server ran the old kernels, "Directly load AOT compilation from path ...").
"""
import atexit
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
    largest E4M3 value). Returned in float32. The scale is the row maximum times float(1/448): torch on the GPU computes
    `/ 448.0` that way (the emulation's quality runs used it), torch on the CPU does a true division; written as a
    multiply, both devices and kernels/xchg_sm86.cu give the same bits."""
    xf = x.float()
    scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-30) * (1.0 / 448.0)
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


XCHG_MAX_ROWS, XCHG_MAX_COLS = 4096, 8192    # the shared buffer: tokens in one engine step x hidden size


def _unlink(path):
    try:
        os.unlink(path)
    except OSError:
        pass


def wrap_all_reduce_xchg(orig, xchg, torch, shm_path, at_exit=atexit.register):
    """CudaCommunicator.all_reduce with the partial sums of a 2-rank group sent through the exchange op. Anything the
    op cannot take (other dtypes or ranks, more than 2 ranks, larger than the shared buffer, columns not a multiple of
    8) stays on NCCL; the test depends only on the tensor's shape and type, so both ranks decide alike.
    The shared file is removed when the process exits (the other rank's mapping stays valid); files of processes that
    were killed are removed by the next server's register()."""
    state = {"ready": False}

    def all_reduce(self, input_):
        if (self.world_size != 2 or input_.dim() != 2 or input_.dtype is not torch.bfloat16
                or not input_.is_contiguous() or input_.shape[0] == 0 or input_.shape[0] > XCHG_MAX_ROWS
                or input_.shape[1] % 8 or input_.shape[1] < 32 or input_.shape[1] > XCHG_MAX_COLS):
            return orig(self, input_)
        if not state["ready"]:                 # first use on this rank; the other rank reaches the same call
            xchg.init(shm_path, self.rank, XCHG_MAX_ROWS, XCHG_MAX_COLS)
            at_exit(_unlink, shm_path)
            state["ready"] = True
        out = torch.empty_like(input_)
        xchg.all_reduce(input_, out)
        return out
    all_reduce.sm86_xchg = True
    return all_reduce


def stale_shm_files(names, alive):
    """Of /dev/shm entries, the exchange files (sm86-xchg-<pid of the engine process>) whose process is gone."""
    out = []
    for n in names:
        if n.startswith("sm86-xchg-") and n[len("sm86-xchg-"):].isdigit() and not alive(int(n[len("sm86-xchg-"):])):
            out.append(n)
    return out


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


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
    xlib = os.environ.get("VLLM_SM86_XCHG")
    if xlib:
        import torch
        from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
        if not getattr(CudaCommunicator.all_reduce, "sm86_xchg", False):
            for n in stale_shm_files(os.listdir("/dev/shm"), _alive):      # left by servers that were killed
                try:
                    os.unlink(os.path.join("/dev/shm", n))
                except OSError:
                    pass
            torch.ops.load_library(xlib)
            # the tensor-parallel workers are children of one engine process: its pid names their shared file
            CudaCommunicator.all_reduce = wrap_all_reduce_xchg(CudaCommunicator.all_reduce, torch.ops.xchg, torch,
                                                               f"/dev/shm/sm86-xchg-{os.getppid()}")
            logger.warning("sm86 plugin: 2-rank all-reduce sends FP8 through host memory (%s)", xlib)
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
