"""Hand-written schedules for the conv2d kernel, applied cumulatively.

Each step returns a new s_tir.Schedule so every optimisation can be
measured on its own:

  1. reorder    - put the output-width loop q innermost (unit stride in memory)
  2. tile       - register-block k x q, vectorize q, unroll k, hoist the init
  3. cache      - accumulate each register tile in a local buffer
  4. parallel   - multithread the outer spatial loops (and the pad stage)

Notation: N K P Q are the spatial loops of the output, C R S the reduction loops.
"""

from tvm import s_tir

from .kernel import ConvShape


def _largest_divisor(n: int, cap: int) -> int:
    return max(d for d in range(1, cap + 1) if n % d == 0)


def step_reorder(func, s: ConvShape):
    """Naive order is n k p q c r s: the innermost loop (s, extent 3) walks the
    filter, so LLVM vectorizes a 3-wide loop and every output is a long
    dependent chain of adds. Moving q innermost makes the inner loop a
    unit-stride sweep over a row of the padded input and the output."""
    sch = s_tir.Schedule(func)
    conv = sch.get_sblock("conv")
    n, k, p, q, c, r, ss = sch.get_loops(conv)
    sch.reorder(n, k, p, c, r, ss, q)
    return sch


def _tiled(func, s: ConvShape, *, cache: bool, parallel: bool,
           vec: int = 16, kt: int = 16, vectorize: bool = True, unroll: bool = True,
           hoist_init: bool = True, epilogue: str | None = None):
    """Shared body of steps 2-4 and of every ablation variant.

    Register tiling: each inner iteration computes a kt x vec tile of outputs
    (kt output channels x vec adjacent output columns), so every input vector
    loaded is reused kt times and every weight scalar vec times.
    vec = 16 fp32 = one AVX-512 register (clipped to a divisor of Q: 14 for Q=56).
    kt = 16 keeps 16 accumulator registers busy; kt = 8 left ~25% on the table
    (found by comparing with MetaSchedule's best trace, see README).
    kt = 1 switches register tiling off (one output channel at a time).

    The boolean switches turn single primitives off for the ablation study.

    epilogue (only for make_conv2d_bias_relu kernels):
      "unfused" - bias and ReLU stay separate passes over the output (each still
                  parallelised and vectorised, so they are fair, optimised kernels)
      "fused"   - bias + ReLU are inlined into the conv's write-back of each
                  register tile, so the output is written to memory exactly once

    Ordering rule (TVM): loop annotations (vectorize/unroll/parallel) must be
    applied while "conv" is still a reduction block, i.e. before
    decompose_reduction splits it into conv_init + conv_update.
    """
    qv = _largest_divisor(s.Q, vec)
    kv = _largest_divisor(s.K, kt)
    sch = s_tir.Schedule(func)
    conv = sch.get_sblock("conv")
    n, k, p, q, c, r, ss = sch.get_loops(conv)
    ko, ki = sch.split(k, [None, kv])
    qo, qi = sch.split(q, [None, qv])
    sch.reorder(n, ko, p, qo, c, r, ss, ki, qi)

    if epilogue == "fused" and not cache:
        raise ValueError("fusion inlines the epilogue into the cache_write block")

    if cache:
        # Accumulate the tile in a tiny local buffer LLVM can keep in
        # registers; write it to `out` once when the reduction finishes.
        wb = sch.cache_write(conv, 0, "local")
        sch.reverse_compute_at(wb, qo)
        if epilogue == "fused":
            # relu(bias(x)) folded into the write-back: out = max(acc + b[k], 0)
            sch.reverse_compute_inline(sch.get_sblock("relu"))
            sch.reverse_compute_inline(sch.get_sblock("bias"))
        if vectorize:
            sch.vectorize(sch.get_loops(wb)[-1])

    if unroll:
        sch.unroll(ki)
    if vectorize:
        sch.vectorize(qi)

    if parallel:
        # Fuse the independent outer loops and split them across threads;
        # also parallelise + vectorise the pad stage.
        sch.parallel(sch.fuse(n, ko, p))
        pn, pc, ph, pw = sch.get_loops(sch.get_sblock("pad"))
        sch.parallel(sch.fuse(pn, pc))
        if vectorize:
            sch.vectorize(pw)

    if epilogue == "unfused":
        for name in ("bias", "relu"):
            bn, bk, bp, bq = sch.get_loops(sch.get_sblock(name))
            if parallel:
                sch.parallel(sch.fuse(bn, bk))
            if vectorize:
                sch.vectorize(bq)

    if hoist_init:
        # Initialise the tile once, outside the c/r/s reduction, instead of a
        # "first iteration?" branch in the hot loop.
        sch.decompose_reduction(conv, c)
        init_loops = sch.get_loops(sch.get_sblock("conv_init"))
        if unroll:
            sch.unroll(init_loops[-2])
        if vectorize:
            sch.vectorize(init_loops[-1])
    return sch


def step_tile(func, s, **kw):
    return _tiled(func, s, cache=False, parallel=False, **kw)


def step_cache(func, s, **kw):
    return _tiled(func, s, cache=True, parallel=False, **kw)


def step_parallel(func, s, **kw):
    return _tiled(func, s, cache=True, parallel=True, **kw)


def all_variants(func, s: ConvShape) -> dict:
    """Cumulative steps: name -> PrimFunc / Schedule, in report order."""
    return {
        "naive": func,
        "1 reorder (q inner)": step_reorder(func, s),
        "2 + reg tile/vectorize": step_tile(func, s),
        "3 + local accumulator": step_cache(func, s),
        "4 + parallel": step_parallel(func, s),
    }


def ablation_variants(func, s: ConvShape, **kw) -> dict:
    """Leave-one-out: the full schedule, then the full schedule minus one primitive.
    The slowdown from removing a primitive is what that primitive contributes
    *given everything else*, which the cumulative steps can't show (order effects)."""
    full = dict(cache=True, parallel=True, **kw)
    return {
        "full schedule": _tiled(func, s, **full),
        "- vectorize": _tiled(func, s, **full, vectorize=False),
        "- unroll": _tiled(func, s, **full, unroll=False),
        "- register tiling (kt=1)": _tiled(func, s, **{**full, "kt": 1}),
        "- local accumulator": _tiled(func, s, **{**full, "cache": False}),
        "- hoisted init": _tiled(func, s, **full, hoist_init=False),
        "- parallel": _tiled(func, s, **{**full, "parallel": False}),
        "- loop reorder": _tiled_no_reorder(func, s),
    }


def _tiled_no_reorder(func, s: ConvShape):
    """Everything except putting the reduction outside the register tile:
    same tiling/vectorize/parallel, but c,r,s stay innermost (naive order)."""
    qv, kv = _largest_divisor(s.Q, 16), _largest_divisor(s.K, 16)
    sch = s_tir.Schedule(func)
    conv = sch.get_sblock("conv")
    n, k, p, q, c, r, ss = sch.get_loops(conv)
    ko, ki = sch.split(k, [None, kv])
    qo, qi = sch.split(q, [None, qv])
    sch.reorder(n, ko, p, qo, ki, qi, c, r, ss)   # reduction innermost
    sch.parallel(sch.fuse(n, ko, p))
    pn, pc, ph, pw = sch.get_loops(sch.get_sblock("pad"))
    sch.parallel(sch.fuse(pn, pc))
    sch.vectorize(pw)
    return sch


def fusion_variants(func_bias_relu, s: ConvShape, **kw) -> dict:
    full = dict(cache=True, parallel=True, **kw)
    return {
        "conv+bias+relu naive": func_bias_relu,
        "conv+bias+relu unfused": _tiled(func_bias_relu, s, **full, epilogue="unfused"),
        "conv+bias+relu fused": _tiled(func_bias_relu, s, **full, epilogue="fused"),
    }
