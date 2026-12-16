"""Hand-written CUDA schedules for the conv2d kernel, applied cumulatively.

  1. bind      - one thread per output element (fuse n,k,p,q -> blocks x threads)
  2. tiled     - 2-level tiling: each thread block computes a K_b x P_b x Q_b output
                 tile, each thread a kr x pr x qr register tile
  3. shared    - + stage the input and weight tiles through shared memory, loaded
                 cooperatively once per chunk of input channels and reused by every
                 thread in the block; padding is computed straight into shared
                 memory, so the separate pad kernel disappears

Every schedule takes `gpu=False` to keep the same loop structure but skip the
thread bindings and use "global" scopes. That version runs on the CPU, so the
tiling/indexing logic is tested against NumPy even on a machine with no GPU
(see tests/test_correctness.py).
"""

from dataclasses import dataclass

from tvm import s_tir

from .kernel import ConvShape


def _div(n: int, cap: int) -> int:
    """Largest divisor of n that is <= cap."""
    return max(d for d in range(1, min(n, cap) + 1) if n % d == 0)


@dataclass(frozen=True)
class GpuTile:
    """Thread-block / per-thread tile sizes. Defaults are tuned for 3x3 layers on a T4."""
    ty: int = 8    # threads along output channels k
    kr: int = 4    # output channels per thread (registers)
    tx: int = 14   # threads along output width q
    qr: int = 4    # output columns per thread (registers)
    pr: int = 2    # output rows per thread (registers) = rows per block
    ci: int = 8    # input channels staged in shared memory per step

    def fit(self, s: ConvShape) -> "GpuTile":
        """Clip every factor to a divisor of the axis it splits."""
        ty = _div(s.K, self.ty)
        kr = _div(s.K // ty, self.kr)
        tx = _div(s.Q, self.tx)
        qr = _div(s.Q // tx, self.qr)
        return GpuTile(ty, kr, tx, qr, _div(s.P, self.pr), _div(s.C, self.ci))


def _bind_elementwise(sch, block: str, gpu: bool, threads: int = 256):
    """One thread per element for a simple elementwise block (pad, bias, relu)."""
    if not gpu:
        return
    loops = sch.get_loops(sch.get_sblock(block))
    bx, tx = sch.split(sch.fuse(*loops), [None, threads])
    sch.bind(bx, "blockIdx.x")
    sch.bind(tx, "threadIdx.x")


def _bind_pad(sch, gpu: bool, threads: int = 256):
    """Padding as its own elementwise kernel."""
    _bind_elementwise(sch, "pad", gpu, threads)


def _has_block(sch, name: str) -> bool:
    try:
        sch.get_sblock(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def step_bind(func, s: ConvShape, gpu: bool = True, threads: int = 256):
    """Baseline: every thread computes one output by itself, reading global memory
    for all C*R*S terms. Correct, but no reuse at all."""
    sch = s_tir.Schedule(func)
    conv = sch.get_sblock("conv")
    n, k, p, q, c, r, ss = sch.get_loops(conv)
    if gpu:
        bx, tx = sch.split(sch.fuse(n, k, p, q), [None, _div(s.N * s.K * s.P * s.Q, threads)])
        sch.bind(bx, "blockIdx.x")
        sch.bind(tx, "threadIdx.x")
    _bind_pad(sch, gpu)
    for name in ("bias", "relu"):
        if _has_block(sch, name):
            _bind_elementwise(sch, name, gpu)
    return sch


def _tiled(func, s: ConvShape, *, shared: bool, gpu: bool, tile: GpuTile,
           shared_input: bool = True, shared_weight: bool = True, fuse_pad: bool = True,
           local_acc: bool = True, unroll: bool = True, epilogue: str | None = None):
    """Shared body of steps 2-3 and of every GPU ablation variant.

    shared=False turns all shared-memory staging off; shared_input / shared_weight /
    fuse_pad turn off one part of it. local_acc=False accumulates straight into
    global memory instead of registers. Register tiling is switched off by passing
    a tile with kr = pr = qr = 1.

    epilogue (make_conv2d_bias_relu kernels only):
      "unfused" - bias and ReLU run as two extra elementwise kernels
      "fused"   - folded into the register write-back: out = max(acc + b[k], 0)
    """
    t = tile.fit(s)
    sch = s_tir.Schedule(func)
    conv = sch.get_sblock("conv")
    n, k, p, q, c, r, ss = sch.get_loops(conv)

    ko, kt, ki = sch.split(k, [None, t.ty, t.kr])   # block | thread.y | register
    po, pi = sch.split(p, [None, t.pr])              # block | register
    qo, qt, qi = sch.split(q, [None, t.tx, t.qr])    # block | thread.x | register
    co, cc = sch.split(c, [None, t.ci])              # shared-memory step | inner
    sch.reorder(n, ko, po, qo, kt, qt, co, cc, r, ss, pi, ki, qi)

    blk = sch.fuse(n, ko, po, qo)
    if gpu:
        sch.bind(blk, "blockIdx.x")
        sch.bind(kt, "threadIdx.y")
        sch.bind(qt, "threadIdx.x")

    if epilogue == "fused" and not local_acc:
        raise ValueError("fusion inlines the epilogue into the register write-back")
    if local_acc:
        # Per-thread accumulators: kr*pr*qr values held in registers.
        acc = sch.cache_write(conv, 0, "local" if gpu else "global")
        sch.reverse_compute_at(acc, qt)
        if epilogue == "fused":
            sch.reverse_compute_inline(sch.get_sblock("relu"))
            sch.reverse_compute_inline(sch.get_sblock("bias"))

    pad_in_shared = False
    if shared:
        # Stage what one chunk of `ci` input channels needs in shared memory, loaded
        # cooperatively by all threads in the block and then reused by all of them:
        #  * the input patch: instead of a separate padding kernel writing a padded
        #    copy to DRAM, the pad block itself is computed straight into shared
        #    memory (zeros at the borders), so padding costs no extra global traffic
        #    (fuse_pad=False: separate pad kernel, then cache_read the padded copy);
        #  * the weight slice: a plain cache_read.
        scope = "shared" if gpu else "global.shared_emu"
        staged = []
        if shared_input:
            if fuse_pad:
                pad = sch.get_sblock("pad")
                sch.set_scope(pad, 0, scope)
                sch.compute_at(pad, co, preserve_unit_loops=True)
                staged.append(pad)
                pad_in_shared = True
            else:
                d = sch.cache_read(conv, "data_pad", scope)
                sch.compute_at(d, co, preserve_unit_loops=True)
                staged.append(d)
        if shared_weight:
            w = sch.cache_read(conv, "weight", scope)
            sch.compute_at(w, co, preserve_unit_loops=True)
            staged.append(w)
        if gpu:
            for blk_ in staged:
                fused = sch.fuse(*sch.get_loops(blk_)[-4:])
                _, ty_, tx_ = sch.split(fused, [None, t.ty, t.tx])
                sch.bind(ty_, "threadIdx.y")
                sch.bind(tx_, "threadIdx.x")

    if unroll:
        for loop in (pi, ki, qi):
            sch.unroll(loop)
    sch.decompose_reduction(conv, co)
    if not pad_in_shared:
        _bind_pad(sch, gpu)
    if epilogue == "unfused":
        for name in ("bias", "relu"):
            _bind_elementwise(sch, name, gpu)
    return sch


def step_tiled(func, s, gpu: bool = True, tile: GpuTile = GpuTile()):
    return _tiled(func, s, shared=False, gpu=gpu, tile=tile)


def step_shared(func, s, gpu: bool = True, tile: GpuTile = GpuTile()):
    return _tiled(func, s, shared=True, gpu=gpu, tile=tile)


def gpu_ablation_variants(func, s: ConvShape, gpu: bool = True, tile: GpuTile = GpuTile()) -> dict:
    """Leave-one-out from the full shared-memory schedule."""
    full = dict(shared=True, gpu=gpu, tile=tile)
    no_reg = GpuTile(tile.ty, 1, tile.tx, 1, 1, tile.ci)
    return {
        "full schedule": _tiled(func, s, **full),
        "- shared memory (all)": _tiled(func, s, **{**full, "shared": False}),
        "- shared input tile": _tiled(func, s, **full, shared_input=False),
        "- shared weight tile": _tiled(func, s, **full, shared_weight=False),
        "- pad fused into shared load": _tiled(func, s, **full, fuse_pad=False),
        "- register tiling (1 output/thread)": _tiled(func, s, **{**full, "tile": no_reg}),
        "- unroll": _tiled(func, s, **full, unroll=False),
        "- register accumulator": _tiled(func, s, **full, local_acc=False),
        "thread binding only": step_bind(func, s, gpu),
    }


def gpu_fusion_variants(func_bias_relu, s: ConvShape, gpu: bool = True,
                        tile: GpuTile = GpuTile()) -> dict:
    full = dict(shared=True, gpu=gpu, tile=tile)
    return {
        "conv+bias+relu naive (4 kernels)": step_bind(func_bias_relu, s, gpu),
        "conv+bias+relu unfused": _tiled(func_bias_relu, s, **full, epilogue="unfused"),
        "conv+bias+relu fused": _tiled(func_bias_relu, s, **full, epilogue="fused"),
    }


def all_gpu_variants(func, s: ConvShape, gpu: bool = True) -> dict:
    return {
        "gpu 1 one thread/output": step_bind(func, s, gpu),
        "gpu 2 + 2-level tiling": step_tiled(func, s, gpu),
        "gpu 3 + shared memory": step_shared(func, s, gpu),
    }
