# Input data: time, clock and power by fill (MI355X)

Each fill has its own rotating ring (per tensor, 512 MiB between uses of a copy, then a 512 MiB read). The output C is never initialised. Baseline: randn (normal, the default everywhere else in this study).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096 x 4096 x 8192 (AITER a16w16), at the power limit.

Run `gemm_pb` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 105 s (3 rounds, PPT 0.71), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 187.207 | baseline | baseline | 1666 | 1589 | 1500 | 2000 | 1401 | 796 | 114 | 1.00 | 60.6 | 896 |
| zeros | 4 | 149.231 | -20.29 (0.18) | +6.53 (0.28) | 2227 | 2182 | 1500 | 2000 | 970 | 522 | 120 | 0.00 | 50.0 | 1124 |
| ones | 4 | 150.729 | -19.49 (0.09) | +5.33 (0.25) | 2180 | 2130 | 1500 | 2000 | 1075 | 590 | 119 | 0.00 | 52.0 | 1113 |
| trig | 4 | 185.580 | -0.87 (0.33) | +0.21 (0.57) | 1684 | 1604 | 1500 | 2000 | 1401 | 797 | 114 | 1.00 | 61.2 | 904 |
| uniform | 4 | 186.045 | -0.62 (0.31) | -0.07 (0.50) | 1675 | 1601 | 1500 | 2000 | 1401 | 796 | 113 | 1.00 | 61.0 | 902 |
| hpl | 4 | 186.245 | -0.51 (0.15) | -0.12 (0.12) | 1673 | 1600 | 1500 | 2000 | 1401 | 797 | 113 | 1.00 | 61.3 | 901 |
| randn_bf16 | 4 | 175.974 | -6.00 (0.33) | -0.11 (0.32) | 1771 | 1704 | 1500 | 2000 | 1401 | 806 | 117 | 1.00 | 58.9 | 953 |

![gemm_pb](fig_gemm_pb.png)

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs randn % (95%) | verdict |
|---|---|---|---|---|---|
| hpl | 3 | 186.355 | 0.035 | -0.36 (-0.44 to -0.28) | changed by less than d |
| randn | 3 | 187.033 | 0.035 |  |  |
| trig | 3 | 185.486 | 0.074 | -0.83 (-0.98 to -0.67) | changed |
| uniform | 3 | 186.151 | 0.064 | -0.47 (-0.60 to -0.34) | changed |

## gemm_short_pb

GEMM 4096 x 4096 x 1024, at the power limit most of the time.

Run `gemm_short_pb` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 60 s (2 rounds, PPT 0.44), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 32.460 | baseline | baseline | 1900 | 1803 | 1500 | 2000 | 1367 | 754 | 145 | 0.69 | 56.2 | 1551 |
| zeros | 4 | 28.261 | -12.94 (0.11) | +1.31 (0.15) | 2211 | 2120 | 1500 | 2000 | 873 | 410 | 151 | 0.00 | 48.2 | 1781 |
| ones | 4 | 28.714 | -11.54 (0.11) | +2.05 (0.14) | 2192 | 2122 | 1500 | 2000 | 951 | 454 | 151 | 0.00 | 48.3 | 1753 |
| trig | 4 | 32.042 | -1.29 (0.10) | +0.41 (0.36) | 1932 | 1837 | 1500 | 2000 | 1351 | 738 | 145 | 0.59 | 56.4 | 1571 |
| uniform | 4 | 32.345 | -0.35 (0.18) | +0.30 (0.22) | 1912 | 1812 | 1500 | 2000 | 1365 | 753 | 145 | 0.69 | 56.1 | 1556 |
| hpl | 4 | 32.420 | -0.12 (0.08) | +0.29 (0.28) | 1908 | 1808 | 1500 | 2000 | 1363 | 754 | 145 | 0.67 | 56.9 | 1553 |

![gemm_short_pb](fig_gemm_short_pb.png)

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs randn % (95%) | verdict |
|---|---|---|---|---|---|
| hpl | 3 | 32.121 | 0.218 | -0.14 (-0.59 to +0.30) | no change above d |
| randn | 3 | 32.166 | 0.151 |  |  |
| trig | 3 | 31.763 | 0.144 | -1.25 (-1.59 to -0.92) | changed |
| uniform | 3 | 32.107 | 0.034 | -0.19 (-0.54 to +0.17) | no change above d |

## gemm_lp

GEMM 2048 x 2048 x 8192, below the power limit.

Run `gemm_lp` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 60 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 139.403 | baseline | baseline | 2273 | 2237 | 1500 | 2000 | 805 | 419 | 90 | 0.00 | 45.1 | 542 |
| zeros | 4 | 135.035 | -3.13 (0.11) | +1.38 (0.17) | 2379 | 2358 | 1500 | 2000 | 552 | 217 | 90 | 0.00 | 43.5 | 559 |
| ones | 4 | 135.774 | -2.60 (0.20) | +1.19 (0.02) | 2362 | 2337 | 1500 | 2000 | 584 | 238 | 89 | 0.00 | 43.6 | 556 |
| trig | 4 | 138.899 | -0.36 (0.09) | -0.20 (0.12) | 2277 | 2242 | 1500 | 2000 | 796 | 413 | 89 | 0.00 | 45.4 | 544 |
| uniform | 4 | 138.942 | -0.33 (0.15) | -0.22 (0.11) | 2276 | 2240 | 1500 | 2000 | 800 | 417 | 89 | 0.00 | 45.0 | 543 |
| hpl | 4 | 138.632 | -0.55 (0.08) | -0.55 (0.08) | 2273 | 2237 | 1500 | 2000 | 801 | 418 | 90 | 0.00 | 45.3 | 545 |

![gemm_lp](fig_gemm_lp.png)

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs randn % (95%) | verdict |
|---|---|---|---|---|---|
| hpl | 3 | 138.610 | 0.028 | -0.24 (-0.84 to +0.36) | undetermined |
| randn | 3 | 138.948 | 0.246 |  |  |
| trig | 3 | 138.943 | 0.154 | -0.00 (-0.51 to +0.50) | no change above d |
| uniform | 3 | 138.751 | 0.072 | -0.14 (-0.70 to +0.41) | undetermined |

## skinny64

GEMM M = 64, N = 65536, K = 8192, memory-bound.

Run `skinny64` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 61 s (2 rounds, PPT 0.16), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 198.096 | baseline | baseline | 2379 | 2366 | 1500 | 2000 | 1323 | 497 | 282 | 0.29 | 50.2 | 5468 |
| zeros | 4 | 198.269 | +0.09 (0.04) | +0.63 (0.16) | 2392 | 2388 | 1500 | 2000 | 956 | 274 | 277 | 0.00 | 47.9 | 5463 |
| ones | 4 | 197.277 | -0.41 (0.06) | -0.02 (0.15) | 2389 | 2383 | 1500 | 2000 | 1013 | 293 | 275 | 0.00 | 47.9 | 5491 |
| trig | 4 | 197.833 | -0.13 (0.12) | +0.08 (0.23) | 2384 | 2370 | 1500 | 2000 | 1299 | 486 | 278 | 0.18 | 50.5 | 5474 |
| uniform | 4 | 197.769 | -0.17 (0.12) | -0.10 (0.24) | 2381 | 2368 | 1500 | 2000 | 1321 | 494 | 283 | 0.27 | 50.1 | 5477 |
| hpl | 4 | 198.065 | -0.02 (0.15) | +0.03 (0.25) | 2380 | 2367 | 1500 | 2000 | 1321 | 494 | 283 | 0.27 | 50.8 | 5468 |

![skinny64](fig_skinny64.png)

