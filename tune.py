"""Auto-tune the same conv2d with MetaSchedule and save the best schedule.

    python tune.py --trials 256            # default layer
    python tune.py --trials 64 --C 128 --H 28 --W 28 --K 128
    python tune.py --device cuda --trials 512   # on a GPU machine (e.g. Colab)

Writes tuning_logs/<shape>/ (MetaSchedule database) and
results/metaschedule_<shape>.py (the best schedule's trace, human-readable),
which run.py picks up automatically.
"""

import argparse
import os
from pathlib import Path

import conv2d  # noqa: F401  (sets TVM_NUM_THREADS before tvm starts)
from tvm.s_tir import meta_schedule as ms

from conv2d import ConvShape, benchmark, build, make_conv2d, verify
from conv2d.harness import make_gpu_target, make_target
import tvm


def main():
    ap = argparse.ArgumentParser()
    for f in ("N", "C", "H", "W", "K", "R", "S", "stride", "pad"):
        ap.add_argument(f"--{f}", type=int, default=getattr(ConvShape, f))
    ap.add_argument("--trials", type=int, default=256)
    ap.add_argument("--mcpu", default="native")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--runner", default="local", choices=["local", "inproc"],
                    help="inproc: time candidates in this process (use if the default "
                         "subprocess runner segfaults, e.g. on macOS)")
    ap.add_argument("--builder-workers", type=int, default=None,  # shared machine: keep this modest
                    help="parallel compile workers (default: number of CPU cores)")
    ap.add_argument("--cost-model", default="xgb", choices=["xgb", "mlp", "random"])
    a = ap.parse_args()
    s = ConvShape(a.N, a.C, a.H, a.W, a.K, a.R, a.S, a.stride, a.pad)

    if a.device == "cuda":
        target, dev = make_gpu_target(), tvm.cuda(0)
        tag = f"{s}_cuda_{target.attrs['arch']}"
    else:
        # MetaSchedule needs the core count in the target to size its parallel loops.
        # Same core count as the runtime thread pool (TVM_NUM_THREADS, set in conv2d/__init__).
        cores = int(os.environ["TVM_NUM_THREADS"])
        target, dev = make_target(a.mcpu, num_cores=cores), tvm.cpu()
        tag = str(s)
    work_dir = Path("tuning_logs") / tag
    func = make_conv2d(s)

    runner = "local"
    if a.runner == "inproc":
        from conv2d.inproc_runner import InProcessRunner
        runner = InProcessRunner()
    builder = ms.builder.LocalBuilder(max_workers=a.builder_workers) if a.builder_workers else "local"

    db = ms.tune_tir(func, target, str(work_dir), max_trials_global=a.trials,
                     runner=runner, builder=builder,
                     num_trials_per_iter=32, seed=a.seed, cost_model=a.cost_model)
    sch = ms.tir_integration.compile_tir(db, func, target)
    if sch is None:
        raise SystemExit("tuning found no valid schedule")

    lib = build(sch, target)
    print(f"[ok] metaschedule: max abs err {verify(lib, s, dev=dev):.2e}")
    print(benchmark(lib, s, f"metaschedule ({a.trials} trials)", dev=dev))

    out = Path("results") / f"metaschedule_{tag}.py"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        f"# Best MetaSchedule trace for {s} after {a.trials} trials (target {target}).\n"
        "# Replay with: sch = s_tir.Schedule(make_conv2d(shape)); apply_trace(sch)\n\n"
        "from tvm import s_tir  # noqa: F401\n\n\n"
        # str(trace) is already a complete `def apply_trace(sch): ...` function.
        + "\n".join(ln for ln in str(sch.trace).splitlines()
                    if not ln.startswith("# from tvm")) + "\n"
    )
    print(f"best trace written to {out}")


if __name__ == "__main__":
    main()
