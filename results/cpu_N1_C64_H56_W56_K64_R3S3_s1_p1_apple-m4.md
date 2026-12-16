CPU: apple-m4. Shape: N1_C64_H56_W56_K64_R3S3_s1_p1. fp32.

Peak model: 563 GFLOP/s  (4 cores x 4.40 GHz [P-core max clock] x 32 FLOP/cycle [NEON: 4 FMA pipes x 4 lanes x 2 (Apple P-core)] (counts every core as a P-core: an overestimate))

tensors: input 0.77 MiB, weight 0.14 MiB, output 0.77 MiB | arithmetic intensity 132 FLOP/B | bias+ReLU unfused adds 3.06 MiB of traffic at only 2 FLOP per 8 bytes

### Schedule steps and baselines

| Variant | Time (ms) | GFLOP/s | % of peak | vs naive |
|---|---:|---:|---:|---:|
| naive | 52.599 | 4.4 | 0.8% | 1.00× |
| 1 reorder (q inner) | 10.202 | 22.7 | 4.0% | 5.16× |
| 2 + reg tile/vectorize | 11.906 | 19.4 | 3.4% | 4.42× |
| 3 + local accumulator | 11.819 | 19.6 | 3.5% | 4.45× |
| 4 + parallel | 3.461 | 66.8 | 11.9% | 15.20× |
| 4 + parallel (kt=16, vec=8) | 1.042 | 222.0 | 39.4% | 50.50× |
| MetaSchedule (best trace) | 2.377 | 97.3 | 17.3% | 22.13× |
| im2col + BLAS GEMM (NumPy) | 0.607 | 381.0 | 67.7% | 86.68× |

### Ablation: full schedule minus one primitive

| Variant | Time (ms) | GFLOP/s | % of peak | vs full schedule |
|---|---:|---:|---:|---:|
| full schedule | 1.071 | 215.9 | 38.3% | 1.00× |
| - vectorize | 1.181 | 195.8 | 34.8% | 0.91× |
| - unroll | 1.061 | 218.0 | 38.7% | 1.01× |
| - register tiling (kt=1) | 3.293 | 70.2 | 12.5% | 0.33× |
| - local accumulator | 0.916 | 252.3 | 44.8% | 1.17× |
| - hoisted init | 2.014 | 114.8 | 20.4% | 0.53× |
| - parallel | 2.747 | 84.2 | 14.9% | 0.39× |
| - loop reorder | 15.281 | 15.1 | 2.7% | 0.07× |

### conv + bias + ReLU: fused vs unfused

Fusion saves 0.192 ms by not moving 3.06 MiB: the unfused epilogue runs at an effective 17 GB/s, i.e. it is bandwidth-bound.

| Variant | Time (ms) | GFLOP/s | % of peak | vs conv+bias+relu unfused | memory traffic (model) |
|---|---:|---:|---:|---:|---:|
| conv+bias+relu naive | 57.449 | 4.0 | 0.7% | 0.02× |  |
| conv+bias+relu unfused | 1.050 | 220.2 | 39.1% | 1.00× | 4.73 MiB |
| conv+bias+relu fused | 0.858 | 269.5 | 47.8% | 1.22× | 1.67 MiB |
