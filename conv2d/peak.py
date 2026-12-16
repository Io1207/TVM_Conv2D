"""Back-of-the-envelope hardware peaks and memory-traffic numbers.

These are *models*, printed with their assumptions so they can be checked:

  CPU peak = cores x clock x FLOP/cycle/core
  GPU peak = SMs x FP32 lanes/SM x 2 (FMA) x clock

Override any of them with environment variables when you know better:
  PEAK_GHZ=3.0  PEAK_FLOP_PER_CYCLE=32  PEAK_CORES=10  PEAK_GFLOPS=500
"""

import os
import re
import platform
from dataclasses import dataclass

import tvm

from .kernel import ConvShape


@dataclass
class Peak:
    gflops: float
    how: str  # human-readable derivation

    def __str__(self):
        return f"{self.gflops:.0f} GFLOP/s  ({self.how})"


# ---------------------------------------------------------------- CPU

def _has(feature: str, target) -> bool:
    return bool(tvm.get_global_func("target.llvm_cpu_has_feature")(feature, target))


def _flop_per_cycle(target) -> tuple[int, str]:
    """fp32 FLOP per cycle per core, from the ISA."""
    mcpu = str(target.attrs.get("mcpu", ""))
    if mcpu.startswith("apple-"):
        return 32, "NEON: 4 FMA pipes x 4 lanes x 2 (Apple P-core)"
    if _has("avx512f", target):
        return 64, "AVX-512: 2 FMA units x 16 lanes x 2"
    if _has("avx2", target) and _has("fma", target):
        return 32, "AVX2: 2 FMA units x 8 lanes x 2"
    if _has("avx", target):
        return 16, "AVX, no FMA: 1 mul + 1 add port x 8 lanes"
    if _has("neon", target):
        return 16, "NEON: 2 FMA pipes x 4 lanes x 2"
    return 8, "SSE: 1 mul + 1 add port x 4 lanes"


_APPLE_GHZ = {"apple-m1": 3.2, "apple-m2": 3.5, "apple-m3": 4.05, "apple-m4": 4.4}


def _cpu_ghz(mcpu: str) -> tuple[float, str]:
    for k, v in _APPLE_GHZ.items():
        if mcpu.startswith(k):
            return v, "P-core max clock"
    try:
        info = open("/proc/cpuinfo").read()
        m = re.search(r"model name.*@\s*([\d.]+)\s*GHz", info)
        if m:
            return float(m.group(1)), "base clock from model name"
        m = re.search(r"cpu MHz\s*:\s*([\d.]+)", info)
        if m:
            return float(m.group(1)) / 1e3, "current clock from /proc/cpuinfo"
    except OSError:
        pass
    return 3.0, "assumed"


def _physical_cores() -> int:
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except ImportError:
        return os.cpu_count() or 1


def cpu_peak(target) -> Peak:
    if "PEAK_GFLOPS" in os.environ:
        return Peak(float(os.environ["PEAK_GFLOPS"]), "PEAK_GFLOPS override")
    mcpu = str(target.attrs.get("mcpu", ""))
    fpc, fpc_how = _flop_per_cycle(target)
    fpc = int(os.environ.get("PEAK_FLOP_PER_CYCLE", fpc))
    ghz, ghz_how = _cpu_ghz(mcpu)
    ghz = float(os.environ.get("PEAK_GHZ", ghz))
    threads = int(os.environ.get("TVM_NUM_THREADS", os.cpu_count() or 1))
    # Hyperthreads share a core's FP units, so count physical cores only.
    cores = int(os.environ.get("PEAK_CORES", min(threads, _physical_cores())))
    note = " (counts every core as a P-core: an overestimate)" if mcpu.startswith("apple-") else ""
    return Peak(cores * ghz * fpc,
                f"{cores} cores x {ghz:.2f} GHz [{ghz_how}] x {fpc} FLOP/cycle [{fpc_how}]{note}")


# ---------------------------------------------------------------- GPU

# FP32 lanes per SM by compute capability (major, minor).
_FP32_PER_SM = {(6, 0): 64, (6, 1): 128, (7, 0): 64, (7, 5): 64, (8, 0): 64,
                (8, 6): 128, (8, 7): 128, (8, 9): 128, (9, 0): 128, (10, 0): 128, (12, 0): 128}


def gpu_peak(dev) -> Peak:
    if "PEAK_GFLOPS" in os.environ:
        return Peak(float(os.environ["PEAK_GFLOPS"]), "PEAK_GFLOPS override")
    major, minor = (int(x) for x in dev.compute_version.split("."))
    lanes = _FP32_PER_SM.get((major, minor), 64)
    ghz = dev.max_clock_rate / 1e6  # CUDA reports kHz
    sms = dev.multi_processor_count
    return Peak(sms * lanes * 2 * ghz,
                f"{sms} SMs x {lanes} FP32 lanes x 2 (FMA) x {ghz:.2f} GHz boost")


# ---------------------------------------------------------------- memory traffic

def tensor_bytes(s: ConvShape) -> dict:
    b = 4  # fp32
    return {
        "input": s.N * s.C * s.H * s.W * b,
        "weight": s.K * s.C * s.R * s.S * b,
        "output": s.N * s.K * s.P * s.Q * b,
    }


def arithmetic_intensity(s: ConvShape) -> float:
    """FLOP per byte of *compulsory* DRAM traffic (read input + weights once,
    write output once). High values mean the kernel can be compute-bound."""
    return s.flops / sum(tensor_bytes(s).values())


def fusion_traffic(s: ConvShape) -> dict:
    """Bytes moved through memory by the conv + bias + ReLU sequence.

    unfused: conv writes O; bias reads O, writes O; relu reads O, writes O  -> 5 O
    fused:   the bias add and max happen in registers before the one write -> 1 O
    (plus the conv's own input/weight reads, identical in both)."""
    t = tensor_bytes(s)
    base = t["input"] + t["weight"]
    return {"unfused": base + 5 * t["output"], "fused": base + t["output"],
            "extra": 4 * t["output"], "output": t["output"]}


def describe(s: ConvShape) -> str:
    t = tensor_bytes(s)
    ft = fusion_traffic(s)
    mb = 1 / 2**20
    return (f"tensors: input {t['input'] * mb:.2f} MiB, weight {t['weight'] * mb:.2f} MiB, "
            f"output {t['output'] * mb:.2f} MiB | arithmetic intensity "
            f"{arithmetic_intensity(s):.0f} FLOP/B | bias+ReLU unfused adds "
            f"{ft['extra'] * mb:.2f} MiB of traffic at only 2 FLOP per 8 bytes")
