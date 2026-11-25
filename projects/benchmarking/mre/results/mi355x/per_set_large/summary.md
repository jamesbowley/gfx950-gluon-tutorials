# Time per set: 32 separately allocated sets (MI355X)

Each tensor its own torch allocation (as bench.py), sets larger than the 256 MiB MALL (read: A + B >= 384 MiB; GEMM: M = N = 12288 at 3072 B, 8192 at 14336 B, 8192 at 16512 B), ring cold. Kernel-trace median per set over 45 laps; CI: median 95% half-width of one set's median. Spread: (slowest - fastest set) / mean. sd: standard deviation of the 32 set medians / mean. N sets: 95th percentile of |mean of N random sets - mean of all 32| / mean (resampled). Two processes = two fresh allocations.

| stride | kernel | process | mean us | spread | sd | CI | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3072 | tile_read | 1 | 13339.4 | 0.24% | 0.05% | 0.04% | 0.07% | 0.07% | 0.04% | 0.03% | 0.02% |
| 3072 | tile_read | 2 | 13337.0 | 0.19% | 0.06% | 0.04% | 0.09% | 0.07% | 0.05% | 0.03% | 0.02% |
| 14336 | tile_read | 1 | 3261.5 | 0.91% | 0.24% | 0.26% | 0.44% | 0.32% | 0.22% | 0.15% | 0.08% |
| 14336 | tile_read | 2 | 3260.2 | 1.09% | 0.25% | 0.25% | 0.54% | 0.33% | 0.23% | 0.15% | 0.09% |
| 16512 | tile_read | 1 | 3115.4 | 1.60% | 0.40% | 0.19% | 0.78% | 0.49% | 0.34% | 0.23% | 0.14% |
| 16512 | tile_read | 2 | 3121.2 | 1.62% | 0.40% | 0.20% | 0.77% | 0.52% | 0.36% | 0.24% | 0.14% |
| 3072 | aiter | 1 | 389.0 | 0.63% | 0.14% | 0.11% | 0.26% | 0.19% | 0.13% | 0.08% | 0.05% |
| 3072 | aiter | 2 | 390.2 | 2.36% | 0.36% | 0.14% | 0.53% | 0.84% | 0.44% | 0.22% | 0.10% |
| 14336 | aiter | 1 | 812.1 | 2.77% | 0.64% | 0.12% | 1.36% | 0.83% | 0.58% | 0.38% | 0.22% |
| 14336 | aiter | 2 | 811.1 | 1.71% | 0.53% | 0.14% | 0.97% | 0.76% | 0.47% | 0.32% | 0.19% |
| 16512 | aiter | 1 | 984.7 | 1.57% | 0.26% | 0.10% | 0.52% | 0.44% | 0.25% | 0.16% | 0.09% |
| 16512 | aiter | 2 | 985.3 | 1.74% | 0.29% | 0.11% | 0.50% | 0.48% | 0.31% | 0.17% | 0.09% |

![time per set](per_set.png)

