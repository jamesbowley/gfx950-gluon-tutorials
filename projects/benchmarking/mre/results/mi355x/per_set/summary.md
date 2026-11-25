# Time per set: 32 separately allocated sets (MI355X)

Each tensor its own torch allocation (as bench.py), A + B >= 96 MiB per set, ring cold. Kernel-trace median per set over 45 laps; CI: median 95% half-width of one set's median. Spread: (slowest - fastest set) / mean. sd: standard deviation of the 32 set medians / mean. N sets: 95th percentile of |mean of N random sets - mean of all 32| / mean (resampled). Two processes = two fresh allocations.

| stride | kernel | process | mean us | spread | sd | CI | N=1 | N=2 | N=4 | N=8 | N=16 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3072 | tile_read | 1 | 862.0 | 0.96% | 0.23% | 0.10% | 0.58% | 0.29% | 0.21% | 0.14% | 0.08% |
| 3072 | tile_read | 2 | 863.4 | 1.19% | 0.34% | 0.11% | 0.64% | 0.44% | 0.31% | 0.21% | 0.12% |
| 14336 | tile_read | 1 | 214.4 | 1.10% | 0.28% | 0.18% | 0.50% | 0.37% | 0.26% | 0.17% | 0.10% |
| 14336 | tile_read | 2 | 214.4 | 0.82% | 0.25% | 0.19% | 0.40% | 0.33% | 0.23% | 0.15% | 0.09% |
| 16512 | tile_read | 1 | 321.3 | 1.98% | 0.50% | 0.34% | 1.07% | 0.71% | 0.46% | 0.31% | 0.17% |
| 16512 | tile_read | 2 | 322.5 | 4.45% | 0.78% | 0.38% | 1.18% | 1.36% | 0.78% | 0.47% | 0.26% |
| 3072 | aiter | 1 | 661.0 | 0.33% | 0.08% | 0.09% | 0.15% | 0.11% | 0.07% | 0.05% | 0.03% |
| 3072 | aiter | 2 | 661.3 | 0.39% | 0.10% | 0.10% | 0.22% | 0.13% | 0.09% | 0.06% | 0.03% |
| 14336 | aiter | 1 | 216.2 | 1.18% | 0.27% | 0.22% | 0.55% | 0.37% | 0.25% | 0.16% | 0.09% |
| 14336 | aiter | 2 | 216.4 | 1.16% | 0.32% | 0.23% | 0.55% | 0.44% | 0.29% | 0.20% | 0.11% |
| 16512 | aiter | 1 | 256.7 | 2.77% | 0.72% | 0.19% | 1.24% | 0.99% | 0.67% | 0.43% | 0.25% |
| 16512 | aiter | 2 | 255.3 | 2.52% | 0.57% | 0.19% | 1.11% | 0.79% | 0.53% | 0.35% | 0.20% |

![time per set](per_set.png)

