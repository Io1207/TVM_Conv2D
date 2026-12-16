CPU: graniterapids. Shape: N8_C64_H56_W56_K256_R1S1_s1_p0. fp32.

Peak model: 294 GFLOP/s  (2 cores x 2.30 GHz [base clock from model name] x 64 FLOP/cycle [AVX-512: 2 FMA units x 16 lanes x 2])

tensors: input 6.12 MiB, weight 0.06 MiB, output 24.50 MiB | arithmetic intensity 26 FLOP/B | bias+ReLU unfused adds 98.00 MiB of traffic at only 2 FLOP per 8 bytes

### Schedule steps and baselines

| Variant | Time (ms) | GFLOP/s | % of peak | vs naive |
|---|---:|---:|---:|---:|
| naive | 207.772 | 4.0 | 1.3% | 1.00× |
| 1 reorder (q inner) | 29.608 | 27.8 | 9.4% | 7.02× |
| 2 + reg tile/vectorize | 9.994 | 82.3 | 27.9% | 20.79× |
| 3 + local accumulator | 9.529 | 86.3 | 29.3% | 21.81× |
| 4 + parallel | 5.777 | 142.3 | 48.3% | 35.96× |
| im2col + BLAS GEMM (NumPy) | 9.145 | 89.9 | 30.5% | 22.72× |

### conv + bias + ReLU: fused vs unfused

Fusion saves 2.056 ms by not moving 98.00 MiB: the unfused epilogue runs at an effective 50 GB/s, i.e. it is bandwidth-bound.

| Variant | Time (ms) | GFLOP/s | % of peak | vs conv+bias+relu unfused | memory traffic (model) |
|---|---:|---:|---:|---:|---:|
| conv+bias+relu naive | 234.704 | 3.5 | 1.2% | 0.03× |  |
| conv+bias+relu unfused | 8.004 | 102.7 | 34.9% | 1.00× | 128.69 MiB |
| conv+bias+relu fused | 5.948 | 138.2 | 46.9% | 1.35× | 30.69 MiB |
