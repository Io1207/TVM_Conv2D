# Conv2D in TVM TensorIR: schedules, ablation, fusion, auto-tuning

A 2D convolution written directly in TensorIR (TVMScript), then optimized by hand with
`s_tir.Schedule` primitives on the CPU (AVX-512) and the GPU (CUDA). Three studies:

1. **Ablation:** what each schedule primitive contributes, measured both cumulatively and
   by leaving one out.
2. **Baselines vs hardware peak:** naive loops, BLAS or cuDNN, and MetaSchedule, reported
   as GFLOP/s and % of a stated peak model.
3. **Operator fusion:** conv + bias + ReLU fused into the register write-back vs separate
   passes, explained with a memory-traffic model.

**CPU headline (2-core AVX-512 Xeon, 1×64×56×56, 64 filters 3×3):** the hand schedule
reaches **69% of peak**, 99× over naive and 3.2× over im2col + OpenBLAS, and matches
MetaSchedule. Fusion is worth **1.35×** on a 1×1 layer, where the unfused epilogue is
bandwidth-bound.

## Layout

```
conv2d/
  kernel.py      ConvShape, make_conv2d(), make_conv2d_bias_relu(): unscheduled TensorIR kernels
  reference.py   NumPy reference (float64 accumulation)
  harness.py     target selection, build, verify, benchmark (TVM time_evaluator)
  schedules.py   hand-written CPU schedules: cumulative steps, ablation, fusion variants
  peak.py        hardware-peak, arithmetic-intensity and memory-traffic models
  report.py      shared result tables
  gpu_schedules.py  hand-written CUDA schedules (thread binding, 2-level tiling, shared memory)
run.py           CPU study: steps, baselines vs peak, --ablation, --fusion (tables -> results/)
gpu.py           verify + benchmark the CUDA schedules against cuDNN (needs an NVIDIA GPU)
colab_gpu.ipynb  runs the whole GPU study on Google Colab
tune.py          MetaSchedule auto-tuning (CPU or --device cuda); saves the best trace to results/
results/         best MetaSchedule trace per shape (readable, replayable)
tests/           correctness across strides, padding, non-square filters, 1x1, batch > 1
```

## Setup

```bash
pip install -r requirements.txt
# python run.py --quick ## just for sanity check, small shape
python run.py --all # steps + ablation + fusion on the default layer (231 MFLOP)
python run.py --fusion --N 8 --K 256 --R 1 --S 1 --pad 0 # where fusion matters
python run.py --C 128 --H 28 --W 28 --K 128
python tune.py --trials 256
python tune.py --runner inproc
TVM_NUM_THREADS=16 python run.py
pytest -q
```

## The kernel

```
out[n,k,p,q] = Σ_{c,r,s} pad(data)[n, c, p·stride + r, q·stride + s] · weight[k,c,r,s]
```

- Layout is NCHW input and OIHW weights.
- `n,k,p,q` are spatial axes and `c,r,s` are reduction axes.
- Padding is a separate block, so a schedule can inline it or compute it per tile.

## CPU results

Machine: 2-core Intel Xeon cloud VM (Granite Rapids, AVX-512), fp32, `TVM_NUM_THREADS=2`.
The VM is noisy (±10–15% on the multithreaded rows). The full tables, including run-to-run
spread, are in `results/cpu_*.md`. Regenerate them with `python run.py --all`.

**Peak model** (`conv2d/peak.py`): 2 cores × 2.3 GHz × 64 FLOP/cycle (2 AVX-512 FMA units
× 16 lanes × 2) = **294 GFLOP/s**. The default layer does 132 FLOP per byte of compulsory
memory traffic, so it is compute-bound, and % of peak is the right measure for it.

### 1. Schedule steps and baselines (1×64×56×56, 64 filters 3×3)

| Variant | Time | GFLOP/s | % of peak | vs naive |
|---|---:|---:|---:|---:|
| naive TensorIR | 113 ms | 2.0 | 0.7% | 1× |
| 1. reorder (`q` innermost) | 3.6 ms | 64 | 22% | 31× |
| 2. + 16×14 register tile, vectorize, unroll | 2.2 ms | 106 | 36% | 52× |
| 3. + local accumulator | 2.0 ms | 115 | 39% | 56× |
| 4. + parallel (2 threads) | 1.1 ms | 203 | **69%** | **99×** |
| MetaSchedule, 256 trials (tuned on Emerald Rapids) | 1.2 ms | 191 | 65% | 93× |
| im2col + OpenBLAS GEMM (NumPy) | 3.7 ms | 63 | 21% | 31× |

**Why the hand schedule tops out around 70%, not 100%:**
- **The layer is small.** It finishes in about 1 ms, so the fork/join of the parallel
  region and the serial pad stage are a visible fraction of it.
- **The tile doesn't divide the vectors evenly.** Q = 56 does not split into whole 16-lane
  vectors (56 = 3.5 × 16), so the tile is 14 wide and 2 of the 16 lanes sit idle.
  That alone caps it at 87.5%.
- **Turbo isn't counted.** The peak assumes the base clock, so the measured % is, if
  anything, an overestimate.

**Why BLAS loses:** im2col builds a 9× larger copy of the input (C·R·S × P·Q) before the
GEMM. That copy is pure memory traffic, and the GEMM shape is short and wide (K = 64), which
BLAS kernels are not tuned for.

### 2. Ablation: the full schedule minus one primitive

| Removed | GFLOP/s | Slowdown | Why |
|---|---:|---:|---|
| (nothing: full schedule) | 213 | 1× | |
| loop reorder (c,r,s innermost) | 4.2 | **50×** | Each output becomes a long dependent chain of adds, and LLVM can only vectorize the 3-wide `s` loop. |
| register tiling (kt = 1) | 45 | 4.8× | Each input vector is reused once instead of 16 times, so the kernel becomes load-bound. |
| hoisted init (`decompose_reduction`) | 51 | 4.2× | A "first iteration?" branch stays inside the hot loop and blocks unrolling and vectorization. |
| vectorize | 103 | 2.1× | LLVM still vectorizes part of the loop on its own, so this is less than 16×. |
| parallel | 118 | 1.8× | 2 cores. Less than 2× because of the pad stage and fork/join. |
| unroll | 120 | 1.8× | Without unrolling, the 16 accumulators can't stay in separate registers. |
| local accumulator (`cache_write`) | 205 | 1.04× | LLVM already promotes the tile to registers once it's unrolled. |

The cumulative steps in study 1 make each primitive look as if it adds a fixed amount, but
the ablation shows they interact. Vectorize, unroll and register tiling each lose about
2–5× on their own, because each one is what lets the others work.

### 3. conv + bias + ReLU: fused vs unfused

In the unfused version, the conv writes its output, the bias pass reads it back and writes
it again, and so does the ReLU pass. That's 5 trips through memory for the output tensor.
The fused version computes `max(acc + b[k], 0)` in registers and writes once. In TensorIR it
is two `reverse_compute_inline` calls into the conv's register write-back block.

| Layer | Output | Extra traffic if unfused | Unfused | Fused | Speedup |
|---|---:|---:|---:|---:|---:|
| 3×3, 64→64, batch 1 | 0.77 MiB | 3.1 MiB | 1.15 ms | 1.10 ms | 1.04× |
| 1×1, 64→256, batch 8 | 24.5 MiB | 98 MiB | 8.00 ms | 5.95 ms | **1.35×** |

The gain follows the traffic model:
- For the 3×3 layer, the extra traffic fits in cache, and the conv does 132 FLOP for every
  byte it writes, so the epilogue is noise.
- For the 1×1 layer, intensity drops to 26 FLOP/B and the output is 24.5 MiB. The unfused
  epilogue takes 2.1 ms to move 98 MiB, an effective **50 GB/s**, which is memory-bandwidth
  speed.
- Fused, the epilogue is practically free: 5.95 ms against 5.78 ms for the conv alone.

## GPU (CUDA)

Open `colab_gpu.ipynb` in Colab with a T4 runtime and choose *Run all*. You can also run it
locally on any NVIDIA GPU:

```bash
pip install -r requirements-gpu.txt   # adds NVRTC; no CUDA toolkit needed
python gpu.py --all                   # steps + tile sweep + ablation + fusion, vs cuDNN
python gpu.py --all --N 8 --K 256 --R 1 --S 1 --pad 0
python tune.py --device cuda --trials 512
```

| Step | What changes |
|---|---|
| 1. one thread per output | Fuse `n,k,p,q` across blocks × threads. No data reuse at all. |
| 2. + 2-level tiling | Each block computes a K_b × P_b × Q_b tile. Each thread holds a kr × pr × qr tile in registers. |
| 3. + shared memory | Per chunk of input channels, threads cooperatively load the input patch and weight slice into shared memory, then all of them reuse it. Padding is computed straight into shared memory, which removes the pad kernel and its DRAM round trip. |

The GPU ablation removes one of the following at a time: all shared memory, the shared input
tile, the shared weight tile, pad fusion, register tiling, unrolling, and the register
accumulator. The fusion study compares 4 kernels (naive), 3 kernels (unfused) and 1 kernel
(fused) against PyTorch eager. The peak model is SMs × FP32 lanes × 2 × boost clock, about
8.1 TFLOP/s for a T4.

The GPU code is tested without a GPU in two ways:
- Every GPU variant's loop nest is built for the CPU without thread bindings and checked
  against NumPy.
- The CUDA kernels are compiled for `sm_75` with NVRTC, and a test checks that the fused
  kernel really is a single launch.

## Notes on TVM 0.27

The API has changed a lot, and most online tutorials are out of date:

- TensorIR is now `tvm.script.tirx` and `@T.prim_func(s_tir=True)`. Blocks are `T.sblock(...)`.
- Scheduling lives in `tvm.s_tir.Schedule`, and auto-tuning in `tvm.s_tir.meta_schedule`.
- Targets are dicts: `{"kind": "llvm", "mcpu": ...}`. The old string form
  `"llvm -mcpu=..."` is rejected.
- `mcpu="native"` silently falls back to `generic`, which means no AVX at all.
  `harness.make_target()` resolves the host CPU name through LLVM instead.
- **`apache-tvm-ffi` 0.1.15 and newer segfault when TVM 0.27 serializes a PrimFunc**
  (`tvm.ir.save_json`). MetaSchedule does this as soon as it creates a `TuneContext`.
  pip installs the newest FFI by default, so `requirements.txt` pins `0.1.14.post1`.
- Declare intermediate buffers with `T.sblock_alloc_buffer`, not `T.alloc_buffer`.
  Only block-level allocations can be moved or re-scoped by `compute_at`, `set_scope` and
  `cache_read`. With `T.alloc_buffer`, `cache_read` on the buffer fails at lowering with
  "duplicate definitions".
- Schedule primitive order matters: `vectorize`, `unroll` and `parallel` must be applied
  before `decompose_reduction`. Afterwards, the update block is no longer a reduction block,
  and TVM rejects them.
