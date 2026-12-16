"""Build / verify / benchmark helpers shared by every schedule variant."""

import os
from dataclasses import dataclass

import numpy as np
import tvm
from tvm import s_tir

from .kernel import ConvShape
from .reference import conv2d_ref

def make_target(mcpu: str = "native", num_cores: int | None = None) -> tvm.target.Target:
    """TVM >= 0.27 takes dict targets (the old "llvm -mcpu=..." strings are rejected).

    mcpu="native" is resolved to the real host CPU name (e.g. "skylake-avx512",
    "apple-m1"). Passing "native" straight to LLVM silently falls back to
    "generic" (SSE2 only), which would make every vectorization result wrong.
    """
    if mcpu == "native":
        mcpu = str(tvm.get_global_func("tvm.codegen.llvm.GetHostCPUName")())
    cfg = {"kind": "llvm", "mcpu": mcpu}
    if num_cores:
        cfg["num-cores"] = num_cores
    return tvm.target.Target(cfg)


def vector_width_bits(target: tvm.target.Target) -> int:
    return int(tvm.get_global_func("target.llvm_get_vector_width")(target))


def make_gpu_target(dev_id: int = 0) -> tvm.target.Target:
    """CUDA target built from the GPU that is actually present (arch, limits)."""
    dev = tvm.cuda(dev_id)
    if not dev.exist:
        raise RuntimeError("no CUDA device visible to TVM")
    return tvm.target.Target({
        "kind": "cuda",
        "arch": "sm_" + dev.compute_version.replace(".", ""),
        "max_threads_per_block": dev.max_threads_per_block,
        "max_num_threads": dev.max_threads_per_block,
        "max_shared_memory_per_block": dev.max_shared_memory_per_block,
        "thread_warp_size": dev.warp_size,
        "registers_per_block": 65536,
    })


def build(func_or_sch, target: tvm.target.Target | None = None):
    """Compile a PrimFunc or an s_tir.Schedule into a runnable module.

    CUDA kernels are compiled with NVRTC by default (needs `cuda-bindings`); if that
    is unavailable we retry once with the nvcc on PATH (Colab has one)."""
    mod = func_or_sch.mod if isinstance(func_or_sch, s_tir.Schedule) else func_or_sch
    target = target or make_target()
    try:
        return tvm.compile(mod, target=target).mod
    except Exception as e:  # noqa: BLE001
        is_cuda = target.kind.name == "cuda"
        if not is_cuda or os.environ.get("TVM_CUDA_COMPILE_MODE") == "nvcc":
            raise
        print(f"[build] NVRTC compile failed ({type(e).__name__}); retrying with nvcc")
        os.environ["TVM_CUDA_COMPILE_MODE"] = "nvcc"
        return tvm.compile(mod, target=target).mod


def _random_inputs(s: ConvShape, seed: int = 0, bias_relu: bool = False):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((s.N, s.C, s.H, s.W)).astype(s.dtype)
    weight = rng.standard_normal((s.K, s.C, s.R, s.S)).astype(s.dtype)
    if not bias_relu:
        return data, weight
    return data, weight, rng.standard_normal((s.K,)).astype(s.dtype)


def _to_dev(s: ConvShape, inputs, dev):
    out = np.zeros((s.N, s.K, s.P, s.Q), dtype=s.dtype)
    return [tvm.runtime.tensor(x, dev) for x in (*inputs, out)]


def verify(lib, s: ConvShape, rtol: float = 1e-4, atol: float = 1e-4, dev=None,
           bias_relu: bool = False) -> float:
    """Run once and compare with NumPy. Returns max abs error; raises on mismatch.
    bias_relu=True: the kernel takes (data, weight, bias, out) and computes
    relu(conv + bias)."""
    dev = dev or tvm.cpu()
    inputs = _random_inputs(s, bias_relu=bias_relu)
    args = _to_dev(s, inputs, dev)
    lib["conv2d"](*args)
    ref = conv2d_ref(inputs[0], inputs[1], s)
    if bias_relu:
        ref = np.maximum(ref + inputs[2][None, :, None, None], 0)
    got = args[-1].numpy()
    # Tolerance scales with reduction length (C*R*S terms summed in fp32).
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol * np.sqrt(s.C * s.R * s.S))
    return float(np.abs(got - ref).max())


@dataclass
class Result:
    name: str
    median_ms: float
    std_ms: float
    gflops: float
    peak_gflops: float | None = None

    @property
    def pct_peak(self) -> float | None:
        return 100 * self.gflops / self.peak_gflops if self.peak_gflops else None

    def __str__(self):
        pk = f"  {self.pct_peak:5.1f}% peak" if self.peak_gflops else ""
        return (f"{self.name:<28} {self.median_ms:10.3f} ms  ±{self.std_ms:7.3f}  "
                f"{self.gflops:8.2f} GFLOP/s{pk}")


def benchmark(lib, s: ConvShape, name: str, repeat: int = 10, min_repeat_ms: int = 200,
              dev=None, bias_relu: bool = False, peak_gflops: float | None = None) -> Result:
    """Time with TVM's time_evaluator: `repeat` samples, each run until >= min_repeat_ms.
    (On GPU, time_evaluator synchronises the device, so this is kernel time.)
    GFLOP/s always counts the conv FLOPs only, so fused and unfused rows compare
    directly: a faster fused kernel shows up as higher GFLOP/s."""
    dev = dev or tvm.cpu()
    args = _to_dev(s, _random_inputs(s, bias_relu=bias_relu), dev)
    timer = lib.time_evaluator("conv2d", dev, number=1, repeat=repeat,
                               min_repeat_ms=min_repeat_ms)
    res = timer(*args)
    med = float(np.median(res.results))
    return Result(name, med * 1e3, float(np.std(res.results)) * 1e3, s.flops / med / 1e9,
                  peak_gflops)
