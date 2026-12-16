"""CPU study: cumulative schedule steps, ablation, baselines vs peak, fusion.

    python run.py                          # steps + baselines (default layer)
    python run.py --ablation               # + leave-one-out ablation
    python run.py --fusion                 # + conv+bias+ReLU fused vs unfused
    python run.py --all                    # everything
    python run.py --all --N 8              # batch 8: output no longer fits in L2
    python run.py --quick                  # tiny shape, correctness only

Every variant is verified against NumPy before it is timed. Tables are also
written to results/cpu_<shape>_<cpu>.md.
"""

import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np

from conv2d import ConvShape, benchmark, build, make_conv2d, verify
from conv2d.harness import _random_inputs, make_target, vector_width_bits
from conv2d.kernel import make_conv2d_bias_relu
from conv2d.peak import cpu_peak, describe, fusion_traffic
from conv2d.reference import conv2d_im2col_gemm
from conv2d.report import Table, run_table
from conv2d.schedules import ablation_variants, all_variants, fusion_variants
from tvm import s_tir


def blas_baseline(s: ConvShape, reps: int = 30):
    """im2col + one BLAS GEMM in NumPy (OpenBLAS/Accelerate), end to end."""
    data, weight = _random_inputs(s)
    conv2d_im2col_gemm(data, weight, s)  # warm-up
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        conv2d_im2col_gemm(data, weight, s)
        ts.append(time.perf_counter() - t)
    med = float(np.median(ts))
    return med * 1e3, s.flops / med / 1e9


def metaschedule_variant(func, s: ConvShape):
    """Replay the best trace saved by tune.py for this shape, if there is one."""
    path = Path(__file__).parent / "results" / f"metaschedule_{s}.py"
    if not path.exists():
        return None
    spec = importlib.util.spec_from_file_location("ms_trace", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sch = s_tir.Schedule(func)
    m.apply_trace(sch)
    return sch


def main():
    ap = argparse.ArgumentParser()
    for f in ("N", "C", "H", "W", "K", "R", "S", "stride", "pad"):
        ap.add_argument(f"--{f}", type=int, default=getattr(ConvShape, f))
    ap.add_argument("--mcpu", default="native", help="LLVM CPU name, e.g. skylake-avx512, apple-m1")
    ap.add_argument("--kt", type=int, default=16, help="register tile: output channels")
    ap.add_argument("--vec", type=int, default=16, help="register tile: output columns")
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--fusion", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--quick", action="store_true", help="tiny shape, verify only")
    a = ap.parse_args()
    a.ablation |= a.all
    a.fusion |= a.all

    s = (ConvShape(C=8, H=12, W=12, K=4) if a.quick else
         ConvShape(a.N, a.C, a.H, a.W, a.K, a.R, a.S, a.stride, a.pad))
    target = make_target(a.mcpu)
    tile = dict(kt=a.kt, vec=a.vec)
    print(f"shape {s}  ->  out {s.N}x{s.K}x{s.P}x{s.Q},  {s.flops / 1e6:.1f} MFLOP")
    print(f"target mcpu={target.attrs['mcpu']}, vector width {vector_width_bits(target)} bits")

    if a.quick:
        func = make_conv2d(s)
        for name, v in {**all_variants(func, s), **ablation_variants(func, s)}.items():
            verify(build(v, target), s)
            print(f"[ok] {name}")
        fb = make_conv2d_bias_relu(s)
        for name, v in fusion_variants(fb, s).items():
            verify(build(v, target), s, bias_relu=True)
            print(f"[ok] {name}")
        return

    peak = cpu_peak(target)
    print(f"peak   {peak}")
    print(f"model  {describe(s)}")

    func = make_conv2d(s)
    tables = []

    # 1. cumulative steps + baselines
    steps = all_variants(func, s)
    if (a.kt, a.vec) != (16, 16):
        from conv2d.schedules import step_parallel
        steps[f"4 + parallel (kt={a.kt}, vec={a.vec})"] = step_parallel(func, s, **tile)
    ms_sch = metaschedule_variant(func, s)
    if ms_sch is not None:
        steps["MetaSchedule (best trace)"] = ms_sch
    tab = run_table("Schedule steps and baselines", steps, s, target, peak, ref_name="naive")
    bms, bgf = blas_baseline(s)
    print(f"{'im2col + BLAS GEMM':<28} {bms:10.3f} ms  {'':9}{bgf:8.2f} GFLOP/s"
          f"  {100 * bgf / peak.gflops:5.1f}% peak")
    tab.add("im2col + BLAS GEMM (NumPy)", bms, bgf, 100 * bgf / peak.gflops)
    tables.append(tab)

    # 2. ablation
    if a.ablation:
        tables.append(run_table("Ablation: full schedule minus one primitive",
                                ablation_variants(func, s, **tile), s, target, peak,
                                ref_name="full schedule"))

    # 3. fusion
    if a.fusion:
        ft = fusion_traffic(s)
        mib = lambda b: f"{b / 2**20:.2f} MiB"  # noqa: E731
        traffic = {"conv+bias+relu unfused": mib(ft["unfused"]),
                   "conv+bias+relu fused": mib(ft["fused"])}
        ftab = run_table("conv + bias + ReLU: fused vs unfused",
                         fusion_variants(make_conv2d_bias_relu(s), s, **tile),
                         s, target, peak, bias_relu=True,
                         ref_name="conv+bias+relu unfused",
                         extra=traffic, extra_col="memory traffic (model)")
        tables.append(ftab)
        times = {r[0]: r[1] for r in ftab.rows}
        saved_ms = times["conv+bias+relu unfused"] - times["conv+bias+relu fused"]
        if saved_ms > 0:
            bw = ft["extra"] / (saved_ms * 1e-3) / 1e9
            note = (f"Fusion saves {saved_ms:.3f} ms by not moving {mib(ft['extra'])}: the unfused "
                    f"epilogue runs at an effective {bw:.0f} GB/s, i.e. it is bandwidth-bound.")
            print(note)
            ftab.title += f"\n\n{note}"

    out = Path("results") / f"cpu_{s}_{target.attrs['mcpu']}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"CPU: {target.attrs['mcpu']}. Shape: {s}. fp32.\n\n"
                   f"Peak model: {peak}\n\n{describe(s)}\n\n"
                   + "\n\n".join(t.markdown() for t in tables) + "\n")
    print(f"\ntables written to {out}")


if __name__ == "__main__":
    main()
