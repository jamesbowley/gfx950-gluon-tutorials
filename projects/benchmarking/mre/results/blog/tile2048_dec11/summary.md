# AITER tile sweep for 2048 × 2048 × 8192 on MI355X

All tiles use the same FP16 buffers, one 256 MiB setup read, rotating graph replay, and the same AITER schedule and K tile.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## square2048

AITER FP16 GEMM 2048 × 2048 × 8192.

Run `square2048` on 0000:95:00.0 (amd-smi 5): warm-up settled after 54 s (2 rounds, PPT 0.49), then 4 measured rounds of 3 s blocks.

| tile | rounds | us per dispatch | vs 256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 64x64 | 4 | 117.099 | -15.24 (0.13) | -15.99 (0.25) | 2282 | 2223 | 1500 | 2000 | 1395 | 819 | 105 | 0.88 | 58.8 | 645 |
| 64x128 | 4 | 92.168 | -33.28 (0.07) | -37.62 (0.24) | 2153 | 2064 | 1500 | 2000 | 1399 | 794 | 114 | 0.97 | 58.6 | 819 |
| 64x256 | 4 | 88.683 | -35.81 (0.10) | -39.79 (0.29) | 2160 | 2086 | 1500 | 2000 | 1355 | 768 | 115 | 0.41 | 57.6 | 851 |
| 128x64 | 4 | 89.181 | -35.45 (0.10) | -39.58 (0.14) | 2156 | 2064 | 1500 | 2000 | 1400 | 808 | 116 | 0.98 | 58.1 | 847 |
| 128x128 | 4 | 70.844 | -48.72 (0.13) | -54.97 (0.12) | 2022 | 1935 | 1500 | 2000 | 1399 | 788 | 126 | 0.97 | 58.7 | 1066 |
| 128x256 | 4 | 101.551 | -26.49 (0.11) | -28.62 (0.10) | 2236 | 2188 | 1500 | 2000 | 1049 | 574 | 107 | 0.00 | 51.5 | 743 |
| 256x64 | 4 | 87.304 | -36.80 (0.14) | -39.65 (0.43) | 2199 | 2130 | 1500 | 2000 | 1325 | 772 | 116 | 0.23 | 57.2 | 865 |
| 256x128 | 4 | 100.895 | -26.97 (0.11) | -28.92 (0.18) | 2241 | 2194 | 1500 | 2000 | 1051 | 578 | 106 | 0.00 | 51.1 | 748 |
| 256x256 | 4 | 138.148 | baseline | baseline | 2303 | 2263 | 1500 | 2000 | 801 | 410 | 90 | 0.00 | 50.3 | 547 |

![square2048](fig_square2048.png)

| Tile | Workgroups | µs | TFLOPS | Slowest die MHz | Socket W | PPT residency |
|---|---|---|---|---|---|---|
| 128x128 | 256 | 70.84 | 970 | 1,935 | 1399 | 0.969 |
| 256x64 | 256 | 87.30 | 787 | 2,130 | 1325 | 0.233 |
| 64x256 | 256 | 88.68 | 775 | 2,086 | 1355 | 0.409 |
| 128x64 | 512 | 89.18 | 771 | 2,064 | 1400 | 0.981 |
| 64x128 | 512 | 92.17 | 746 | 2,064 | 1399 | 0.969 |
| 256x128 | 128 | 100.89 | 681 | 2,194 | 1051 | 0.000 |
| 128x256 | 128 | 101.55 | 677 | 2,188 | 1049 | 0.000 |
| 64x64 | 1024 | 117.10 | 587 | 2,223 | 1395 | 0.878 |
| 256x256 | 64 | 138.15 | 497 | 2,263 | 801 | 0.000 |

