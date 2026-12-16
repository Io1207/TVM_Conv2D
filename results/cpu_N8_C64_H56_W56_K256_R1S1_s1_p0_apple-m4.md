CPU: apple-m4. Shape: N8_C64_H56_W56_K256_R1S1_s1_p0. fp32.

Peak model: 563 GFLOP/s  (4 cores x 4.40 GHz [P-core max clock] x 32 FLOP/cycle [NEON: 4 FMA pipes x 4 lanes x 2 (Apple P-core)] (counts every core as a P-core: an overestimate))

tensors: input 6.12 MiB, weight 0.06 MiB, output 24.50 MiB | arithmetic intensity 26 FLOP/B | bias+ReLU unfused adds 98.00 MiB of traffic at only 2 FLOP per 8 bytes

### Schedule steps and baselines

| Variant | Time (ms) | GFLOP/s | % of peak | vs naive |
|---|---:|---:|---:|---:|
| naive | 152.247 | 5.4 | 1.0% | 1.00× |
| 1 reorder (q inner) | 34.057 | 24.1 | 4.3% | 4.47× |
| 2 + reg tile/vectorize | 94.080 | 8.7 | 1.6% | 1.62× |
| 3 + local accumulator | 95.536 | 8.6 | 1.5% | 1.59× |
| 4 + parallel | 26.550 | 31.0 | 5.5% | 5.73× |
| 4 + parallel (kt=8, vec=8) | 2.708 | 303.6 | 53.9% | 56.22× |
| im2col + BLAS GEMM (NumPy) | 4.009 | 205.0 | 36.4% | 37.97× |

### conv + bias + ReLU: fused vs unfused

Fusion saves 1.314 ms by not moving 98.00 MiB: the unfused epilogue runs at an effective 78 GB/s, i.e. it is bandwidth-bound.

| Variant | Time (ms) | GFLOP/s | % of peak | vs conv+bias+relu unfused | memory traffic (model) |
|---|---:|---:|---:|---:|---:|
| conv+bias+relu naive | 148.453 | 5.5 | 1.0% | 0.03× |  |
| conv+bias+relu unfused | 4.204 | 195.5 | 34.7% | 1.00× | 128.69 MiB |
| conv+bias+relu fused | 2.890 | 284.4 | 50.5% | 1.45× | 30.69 MiB |
