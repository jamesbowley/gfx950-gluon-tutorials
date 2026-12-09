# do_bench and its cache flush against the recipe (MI355X)

do_bench's times are per kernel (one event pair each); the recipe's are the event span of a 4 ms graph replay divided by its dispatches.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 126 s (5 rounds, PPT 0.96), then 4 measured rounds of 5 s blocks.

| method | rounds | us per dispatch | vs recipe % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 4 | 187.222 | baseline | baseline | 1663 | 1588 | 1500 | 2000 | 1401 | 789 | 114 | 1.00 | 61.8 | 896 |
| dobench | 4 | 184.560 | -1.42 (0.10) | +6.62 (0.31) | 1798 | 1681 | 1500 | 2000 | 1366 | 748 | 138 | 0.95 | 58.8 | 1592 |
| dobench_readflush | 4 | 178.694 | -4.56 (0.25) | +11.64 (0.43) | 1945 | 1863 | 1500 | 2000 | 1367 | 707 | 159 | 0.90 | 58.0 | 2193 |
| dobench_noflush | 4 | 177.322 | -5.29 (0.12) | -1.67 (0.40) | 1726 | 1701 | 1500 | 2000 | 1369 | 823 | 56 | 0.98 | 61.6 | 135 |
| cudagraph | 4 | 177.675 | -5.10 (0.20) | -2.98 (0.27) | 1700 | 1675 | 1500 | 2000 | 1390 | 841 | 57 | 0.99 | 62.7 | 139 |

![gemm_pb](fig_gemm_pb.png)

| method | us | rate | vs recipe % | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| recipe | 187.222 | 1468 TFLOPS | baseline | 1663 | 1401 | 1.00 |
| dobench | 184.560 | 1489 TFLOPS | -1.42 | 1798 | 1366 | 0.95 |
| dobench_readflush | 178.694 | 1538 TFLOPS | -4.56 | 1945 | 1367 | 0.90 |
| dobench_noflush | 177.322 | 1550 TFLOPS | -5.29 | 1726 | 1369 | 0.98 |
| cudagraph | 177.675 | 1547 TFLOPS | -5.10 | 1700 | 1390 | 0.99 |

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 177.595 | 0.084 | -5.16 (-5.33 to -5.00) | changed |
| dobench_noflush | 3 | 177.217 | 0.088 | -5.36 (-5.54 to -5.19) | changed |
| dobench | 3 | 184.196 | 0.028 | -1.64 (-1.72 to -1.55) | changed |
| dobench_readflush | 3 | 178.325 | 0.033 | -4.77 (-4.86 to -4.69) | changed |
| recipe | 3 | 187.263 | 0.042 |  |  |

## skinny64

GEMM M=64, N=65536, K=8192, 64x256 tile.

Run `skinny64` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 76 s (3 rounds, PPT 0.44), then 4 measured rounds of 5 s blocks.

| method | rounds | us per dispatch | vs recipe % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 4 | 183.908 | baseline | baseline | 2353 | 2340 | 1500 | 2000 | 1381 | 514 | 294 | 0.66 | 51.9 | 5890 |
| dobench | 4 | 225.847 | +22.80 (0.06) | +18.43 (0.41) | 2269 | 2230 | 1500 | 2000 | 1165 | 395 | 268 | 0.13 | 49.3 | 5179 |
| dobench_readflush | 4 | 185.017 | +0.60 (0.12) | -2.13 (0.11) | 2289 | 2244 | 1500 | 2000 | 1250 | 417 | 285 | 0.18 | 49.9 | 5811 |
| dobench_noflush | 4 | 184.497 | +0.32 (0.04) | -0.19 (0.16) | 2341 | 2326 | 1500 | 2000 | 1334 | 493 | 281 | 0.52 | 51.1 | 5661 |
| cudagraph | 4 | 183.708 | -0.11 (0.05) | -0.60 (0.23) | 2341 | 2325 | 1500 | 2000 | 1365 | 506 | 288 | 0.70 | 51.6 | 5841 |

![skinny64](fig_skinny64.png)

| method | us | rate | vs recipe % | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| recipe | 183.908 | 374 TFLOPS | baseline | 2353 | 1381 | 0.66 |
| dobench | 225.847 | 304 TFLOPS | +22.80 | 2269 | 1165 | 0.13 |
| dobench_readflush | 185.017 | 371 TFLOPS | +0.60 | 2289 | 1250 | 0.18 |
| dobench_noflush | 184.497 | 372 TFLOPS | +0.32 | 2341 | 1334 | 0.52 |
| cudagraph | 183.708 | 374 TFLOPS | -0.11 | 2341 | 1365 | 0.70 |

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 185.763 | 0.972 | -6.94 (-9.18 to -4.70) | changed |
| dobench_noflush | 3 | 200.689 | 0.179 | +0.54 (+0.12 to +0.96) | changed |
| dobench | 3 | 242.024 | 0.377 | +21.25 (+20.13 to +22.37) | changed |
| dobench_readflush | 3 | 201.475 | 0.037 | +0.94 (+0.84 to +1.03) | changed |
| recipe | 3 | 199.609 | 0.044 |  |  |

## read64

64 MiB read.

Run `read64` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 127 s (5 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| method | rounds | us per dispatch | vs recipe % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 4 | 11.808 | baseline | baseline | 2314 | 2271 | 1500 | 2000 | 1011 | 258 | 275 | 0.00 | 45.8 | 5686 |
| dobench | 4 | 14.355 | +21.57 (0.16) | +14.91 (0.40) | 2187 | 1681 | 1500 | 2000 | 748 | 189 | 203 | 0.00 | 44.8 | 3843 |
| dobench_readflush | 4 | 14.847 | +25.74 (0.35) | +27.98 (0.42) | 2355 | 2323 | 1500 | 2000 | 995 | 250 | 263 | 0.02 | 45.5 | 5310 |
| dobench_noflush | 4 | 15.206 | +28.78 (0.76) | +32.75 (1.09) | 2385 | 2372 | 1500 | 2000 | 484 | 161 | 48 | 0.00 | 43.5 | 1 |
| cudagraph | 4 | 10.592 | -10.30 (0.22) | -7.31 (0.26) | 2391 | 2387 | 1500 | 2000 | 680 | 272 | 49 | 0.00 | 45.0 | 3 |

![read64](fig_read64.png)

| method | us | rate | vs recipe % | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| recipe | 11.808 | 5.68 TB/s | baseline | 2314 | 1011 | 0.00 |
| dobench | 14.355 | 4.67 TB/s | +21.57 | 2187 | 748 | 0.00 |
| dobench_readflush | 14.847 | 4.52 TB/s | +25.74 | 2355 | 995 | 0.02 |
| dobench_noflush | 15.206 | 4.41 TB/s | +28.78 | 2385 | 484 | 0.00 |
| cudagraph | 10.592 | 6.34 TB/s | -10.30 | 2391 | 680 | 0.00 |

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 10.556 | 0.259 | -10.16 (-10.66 to -9.66) | changed |
| dobench_noflush | 3 | 13.795 | 4.927 | +17.41 (+3.04 to +31.77) | changed |
| dobench | 3 | 14.452 | 0.550 | +23.00 (+21.36 to +24.64) | changed |
| dobench_readflush | 3 | 14.806 | 0.031 | +26.01 (+25.82 to +26.21) | changed |
| recipe | 3 | 11.750 | 0.091 |  |  |

## gemm_short

GEMM 2048x2048x1024, 128x128 tile.

Run `gemm_short` on 0000:e5:00.0 (amd-smi 6): warm-up settled after 76 s (3 rounds, PPT 0.09), then 4 measured rounds of 5 s blocks.

| method | rounds | us per dispatch | vs recipe % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | 4 | 13.150 | baseline | baseline | 2163 | 2113 | 1500 | 2000 | 1231 | 666 | 130 | 0.12 | 51.8 | 1276 |
| dobench | 4 | 14.526 | +10.46 (0.26) | +13.43 (0.19) | 2221 | 2111 | 1500 | 2000 | 819 | 319 | 162 | 0.05 | 45.8 | 2431 |
| dobench_readflush | 4 | 16.094 | +22.39 (0.25) | +30.83 (0.02) | 2312 | 2280 | 1500 | 2000 | 992 | 303 | 247 | 0.06 | 46.2 | 4752 |
| dobench_noflush | 4 | 19.689 | +49.72 (1.64) | +53.76 (1.33) | 2221 | 2179 | 1500 | 2000 | 620 | 354 | 58 | 0.05 | 45.3 | 196 |
| cudagraph | 4 | 10.941 | -16.80 (0.16) | -20.18 (0.17) | 2075 | 2010 | 1500 | 2000 | 1079 | 669 | 71 | 0.18 | 49.8 | 426 |

![gemm_short](fig_gemm_short.png)

| method | us | rate | vs recipe % | clock MHz | socket W | PPT |
|---|---|---|---|---|---|---|
| recipe | 13.150 | 653 TFLOPS | baseline | 2163 | 1231 | 0.12 |
| dobench | 14.526 | 591 TFLOPS | +10.46 | 2221 | 819 | 0.05 |
| dobench_readflush | 16.094 | 534 TFLOPS | +22.39 | 2312 | 992 | 0.06 |
| dobench_noflush | 19.689 | 436 TFLOPS | +49.72 | 2221 | 620 | 0.05 |
| cudagraph | 10.941 | 785 TFLOPS | -16.80 | 2075 | 1079 | 0.18 |

--full runs (one process per condition and repeat):

| condition | runs | us | SD between runs % | vs recipe % (95%) | verdict |
|---|---|---|---|---|---|
| cudagraph | 3 | 10.905 | 0.091 | -15.42 (-15.85 to -15.00) | changed |
| dobench_noflush | 3 | 17.609 | 4.908 | +36.57 (+19.94 to +53.19) | changed |
| dobench | 3 | 14.514 | 0.116 | +12.56 (+12.16 to +12.96) | changed |
| dobench_readflush | 3 | 15.565 | 0.382 | +20.71 (+19.73 to +21.69) | changed |
| recipe | 3 | 12.894 | 0.197 |  |  |

