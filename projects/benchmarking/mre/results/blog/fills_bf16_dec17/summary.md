# Input data: time, clock and power by fill (MI355X)

Each fill has its own rotating ring (per tensor, 512 MiB between uses of a copy, then a 512 MiB read). The output C is never initialised. Baseline: randn (normal, the default everywhere else in this study).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb_bf16

GEMM 4096 x 4096 x 8192 (AITER a16w16), BF16, at the power limit.

Run `gemm_pb_bf16` on 0000:95:00.0 (amd-smi 5): warm-up settled after 120 s (4 rounds, PPT 0.66), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 174.292 | baseline | baseline | 1799 | 1726 | 1500 | 2000 | 1401 | 804 | 121 | 1.00 | 61.3 | 963 |
| zeros | 4 | 150.911 | -13.42 (0.19) | +7.91 (0.21) | 2242 | 2202 | 1500 | 2000 | 952 | 502 | 123 | 0.00 | 51.4 | 1112 |
| ones | 4 | 151.120 | -13.29 (0.12) | +6.06 (0.19) | 2201 | 2157 | 1500 | 2000 | 1066 | 577 | 122 | 0.00 | 52.2 | 1110 |
| trig | 4 | 172.119 | -1.25 (0.28) | -0.01 (0.22) | 1821 | 1754 | 1500 | 2000 | 1400 | 805 | 122 | 0.99 | 62.0 | 975 |
| uniform | 4 | 172.874 | -0.81 (0.27) | -0.11 (0.18) | 1812 | 1748 | 1500 | 2000 | 1401 | 803 | 122 | 0.99 | 62.5 | 971 |
| hpl | 4 | 172.924 | -0.78 (0.48) | -0.16 (0.35) | 1810 | 1741 | 1500 | 2000 | 1401 | 803 | 122 | 1.00 | 62.0 | 970 |

![gemm_pb_bf16](fig_gemm_pb_bf16.png)

## gemm_lp_bf16

GEMM 2048 x 2048 x 8192, BF16, below the power limit.

Run `gemm_lp_bf16` on 0000:95:00.0 (amd-smi 5): warm-up settled after 60 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 137.185 | baseline | baseline | 2315 | 2284 | 1500 | 2000 | 766 | 386 | 92 | 0.00 | 47.1 | 550 |
| zeros | 4 | 134.561 | -1.91 (0.04) | +1.25 (0.13) | 2390 | 2383 | 1500 | 2000 | 550 | 214 | 91 | 0.00 | 45.6 | 561 |
| ones | 4 | 134.923 | -1.65 (0.13) | +1.21 (0.11) | 2382 | 2372 | 1500 | 2000 | 587 | 239 | 91 | 0.00 | 45.8 | 560 |
| trig | 4 | 136.960 | -0.16 (0.08) | +0.08 (0.08) | 2321 | 2289 | 1500 | 2000 | 756 | 378 | 92 | 0.00 | 47.3 | 551 |
| uniform | 4 | 137.278 | +0.07 (0.21) | +0.36 (0.14) | 2322 | 2289 | 1500 | 2000 | 758 | 380 | 91 | 0.00 | 47.0 | 550 |
| hpl | 4 | 137.299 | +0.08 (0.13) | +0.28 (0.17) | 2320 | 2288 | 1500 | 2000 | 760 | 381 | 91 | 0.00 | 47.3 | 550 |

![gemm_lp_bf16](fig_gemm_lp_bf16.png)

## skinny64_bf16

GEMM M = 64, N = 65536, K = 8192, BF16, memory-bound.

Run `skinny64_bf16` on 0000:95:00.0 (amd-smi 5): warm-up settled after 62 s (2 rounds, PPT 0.01), then 4 measured rounds of 5 s blocks.

| fill | rounds | us per dispatch | vs randn % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| randn | 4 | 200.604 | baseline | baseline | 2388 | 2375 | 1500 | 2000 | 1239 | 446 | 282 | 0.02 | 50.7 | 5399 |
| zeros | 4 | 200.873 | +0.13 (0.11) | +0.23 (0.23) | 2391 | 2382 | 1500 | 2000 | 935 | 262 | 276 | 0.00 | 49.2 | 5393 |
| ones | 4 | 200.727 | +0.06 (0.08) | +0.00 (0.13) | 2387 | 2375 | 1500 | 2000 | 993 | 284 | 276 | 0.00 | 49.2 | 5397 |
| trig | 4 | 200.529 | -0.04 (0.10) | -0.03 (0.30) | 2388 | 2376 | 1500 | 2000 | 1207 | 429 | 278 | 0.00 | 51.1 | 5401 |
| uniform | 4 | 200.616 | +0.01 (0.09) | +0.09 (0.14) | 2390 | 2378 | 1500 | 2000 | 1227 | 439 | 281 | 0.01 | 50.6 | 5399 |
| hpl | 4 | 200.557 | -0.02 (0.04) | -0.00 (0.16) | 2389 | 2376 | 1500 | 2000 | 1232 | 439 | 282 | 0.02 | 51.1 | 5401 |

![skinny64_bf16](fig_skinny64_bf16.png)

