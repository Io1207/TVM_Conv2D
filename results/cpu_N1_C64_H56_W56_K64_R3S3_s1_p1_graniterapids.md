CPU: graniterapids. Shape: N1_C64_H56_W56_K64_R3S3_s1_p1. fp32.

Peak model: 294 GFLOP/s  (2 cores x 2.30 GHz [base clock from model name] x 64 FLOP/cycle [AVX-512: 2 FMA units x 16 lanes x 2])

tensors: input 0.77 MiB, weight 0.14 MiB, output 0.77 MiB | arithmetic intensity 132 FLOP/B | bias+ReLU unfused adds 3.06 MiB of traffic at only 2 FLOP per 8 bytes

### Schedule steps and baselines

| Variant | Time (ms) | GFLOP/s | % of peak | vs naive |
|---|---:|---:|---:|---:|
| naive | 112.883 | 2.0 | 0.7% | 1.00× |
| 1 reorder (q inner) | 3.590 | 64.4 | 21.9% | 31.44× |
| 2 + reg tile/vectorize | 2.173 | 106.4 | 36.1% | 51.94× |
| 3 + local accumulator | 2.009 | 115.1 | 39.1% | 56.19× |
| 4 + parallel | 1.136 | 203.5 | 69.1% | 99.34× |
| MetaSchedule (best trace) | 1.209 | 191.2 | 64.9% | 93.35× |
| im2col + BLAS GEMM (NumPy) | 3.692 | 62.6 | 21.3% | 30.58× |

### Ablation: full schedule minus one primitive

| Variant | Time (ms) | GFLOP/s | % of peak | vs full schedule |
|---|---:|---:|---:|---:|
| full schedule | 1.085 | 213.2 | 72.4% | 1.00× |
| - vectorize | 2.244 | 103.0 | 35.0% | 0.48× |
| - unroll | 1.920 | 120.5 | 40.9% | 0.57× |
| - register tiling (kt=1) | 5.190 | 44.5 | 15.1% | 0.21× |
| - local accumulator | 1.127 | 205.2 | 69.7% | 0.96× |
| - hoisted init | 4.558 | 50.7 | 17.2% | 0.24× |
| - parallel | 1.953 | 118.4 | 40.2% | 0.56× |
| - loop reorder | 54.732 | 4.2 | 1.4% | 0.02× |

### conv + bias + ReLU: fused vs unfused

Fusion saves 0.048 ms by not moving 3.06 MiB: the unfused epilogue runs at an effective 67 GB/s, i.e. it is bandwidth-bound.

| Variant | Time (ms) | GFLOP/s | % of peak | vs conv+bias+relu unfused | memory traffic (model) |
|---|---:|---:|---:|---:|---:|
| conv+bias+relu naive | 107.681 | 2.1 | 0.7% | 0.01× |  |
| conv+bias+relu unfused | 1.150 | 201.0 | 68.3% | 1.00× | 4.73 MiB |
| conv+bias+relu fused | 1.102 | 209.8 | 71.3% | 1.04× | 1.67 MiB |
