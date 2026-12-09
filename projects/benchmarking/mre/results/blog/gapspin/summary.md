# An isolated kernel after a gap, the gap on the GPU (MI355X)

Each burst of 4 target dispatches is followed by a spin kernel on one workgroup; the targets' own time is the time per target minus the spin's own time / 4, measured in the same rounds. No host gap and no trace in the timed region. Clock, power and PPT in the main table are the block's means, target and gap together.

**Correction (blog_readgap.py, 9 Dec):** after gaps of 5 and 20 ms the subtraction is biased. A spin timed alone costs 5.1 to 6.9 us more per dispatch than the same spin between other kernels (0.4 us at 1 ms), so 'minus spin' reads each target 1.3 to 1.7 us fast at those gaps. The 64 MiB read's -11% at 5 and 20 ms is entirely that bias: timed by its own stamps it is unchanged. The empty-kernel 'corrected' column does not remove it. For the power-bound GEMM, removing 1.27 to 1.31 us gives -3.8% (5 ms) and -3.5% (20 ms).

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

Run `gemm_pb` on 0000:95:00.0 (amd-smi 5): warm-up settled after 171 s (2 rounds, PPT 0.20), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs none % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 4 | 183.048 | baseline | baseline | 1714 | 1641 | 1500 | 2000 | 1401 | 811 | 114 | 1.00 | 56.9 | 917 |
| empty | 4 | 1.555 | -99.15 (0.00) | -98.82 (0.02) | 2389 | 2374 | 1500 | 2000 | 307 | 70 | 47 | 0.00 | 42.9 | 0 |
| gap10us | 4 | 184.312 | +0.69 (0.25) | +1.87 (3.06) | 1734 | 1656 | 1500 | 2000 | 1401 | 813 | 114 | 1.00 | 57.0 | 910 |
| gap100us | 4 | 198.197 | +8.28 (0.35) | +18.83 (0.95) | 1881 | 1812 | 1500 | 2000 | 1396 | 824 | 109 | 0.94 | 57.0 | 847 |
| gap1ms | 4 | 422.642 | +130.89 (0.61) | +192.69 (3.25) | 2173 | 2122 | 1500 | 2000 | 844 | 459 | 77 | 0.29 | 47.5 | 397 |
| gap5ms | 4 | 1426.509 | +679.31 (0.68) | +938.50 (14.42) | 2284 | 2268 | 1500 | 2000 | 447 | 170 | 56 | 0.14 | 45.1 | 117 |
| gap20ms | 4 | 5177.133 | +2728.30 (2.69) | +3789.47 (53.32) | 2357 | 2342 | 1500 | 2000 | 343 | 95 | 50 | 0.04 | 43.2 | 33 |
| spin10us | 4 | 10.960 | -94.01 (0.01) | -91.65 (0.12) | 2390 | 2375 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 43.4 | 0 |
| spin100us | 4 | 101.168 | -44.73 (0.05) | -22.96 (1.09) | 2389 | 2375 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 42.6 | 0 |
| spin1ms | 4 | 1002.485 | +447.66 (0.53) | +663.47 (10.92) | 2390 | 2375 | 1500 | 2000 | 304 | 67 | 47 | 0.00 | 44.4 | 0 |
| spin5ms | 4 | 5006.997 | +2635.35 (2.63) | +3713.47 (53.14) | 2390 | 2376 | 1500 | 2000 | 302 | 66 | 47 | 0.00 | 43.4 | 0 |
| spin20ms | 4 | 20007.179 | +10830.04 (10.50) | +15137.39 (216.04) | 2390 | 2377 | 1500 | 2000 | 302 | 66 | 47 | 0.00 | 43.5 | 0 |
| null10us | 4 | 4.387 | -97.60 (0.00) | -96.66 (0.05) | 2389 | 2375 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 42.7 | 0 |
| null100us | 4 | 27.004 | -85.25 (0.04) | -79.44 (0.31) | 2389 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.8 | 0 |
| null1ms | 4 | 252.436 | +37.91 (0.13) | +92.24 (2.75) | 2389 | 2375 | 1500 | 2000 | 304 | 67 | 47 | 0.00 | 43.6 | 0 |
| null5ms | 4 | 1253.949 | +585.04 (0.66) | +855.00 (13.34) | 2390 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.9 | 0 |
| null20ms | 4 | 5003.987 | +2633.71 (2.63) | +3710.56 (53.91) | 2389 | 2374 | 1500 | 2000 | 304 | 67 | 47 | 0.00 | 45.0 | 0 |

![gemm_pb](fig_gemm_pb.png)

The targets' own time after a gap, bursts of 4, against none in the same round. 'Minus spin': time per target minus the spin alone / 4. 'Residual': what bursts of empty kernels with the same spin take beyond 4 empty kernels and the spin alone (the transitions around a spin, per gap). 'Corrected': time per target - time per empty kernel in its bursts + an empty kernel back to back, which removes that residual (assuming the transitions around a target are those around an empty kernel).

| gap | spin us planned | rounds | minus spin us | minus spin vs none % (95%) | residual us per gap | corrected us | corrected vs none % (95%) | block clock MHz | block socket W | block PPT |
|---|---|---|---|---|---|---|---|---|---|---|
| gap10us | 10 | 4 | 181.572 | -0.81 (0.25) | +0.37 | 181.480 | -0.86 (0.25) | 1734 | 1401 | 1.00 |
| gap100us | 100 | 4 | 172.905 | -5.54 (0.35) | +0.63 | 172.748 | -5.63 (0.38) | 1881 | 1396 | 0.94 |
| gap1ms | 1000 | 4 | 172.020 | -6.02 (0.62) | +1.04 | 171.760 | -6.17 (0.62) | 2173 | 844 | 0.29 |
| gap5ms | 5000 | 4 | 174.760 | -4.53 (0.05) | +2.58 | 174.116 | -4.88 (0.05) | 2284 | 447 | 0.14 |
| gap20ms | 20000 | 4 | 175.338 | -4.21 (0.09) | +2.55 | 174.701 | -4.56 (0.09) | 2357 | 343 | 0.04 |

## gemm_lp

GEMM 2048x2048x8192, 256x256 tile (64 tiles).

Run `gemm_lp` on 0000:95:00.0 (amd-smi 5): warm-up settled after 171 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs none % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 4 | 138.216 | baseline | baseline | 2297 | 2265 | 1500 | 2000 | 796 | 410 | 89 | 0.00 | 45.4 | 546 |
| empty | 4 | 1.558 | -98.87 (0.00) | -98.83 (0.00) | 2389 | 2376 | 1500 | 2000 | 305 | 69 | 47 | 0.00 | 42.3 | 0 |
| gap10us | 4 | 140.964 | +1.99 (0.19) | +2.04 (0.05) | 2298 | 2266 | 1500 | 2000 | 796 | 403 | 88 | 0.00 | 45.6 | 536 |
| gap100us | 4 | 163.407 | +18.23 (0.14) | +19.62 (1.23) | 2324 | 2296 | 1500 | 2000 | 684 | 333 | 79 | 0.00 | 44.7 | 417 |
| gap1ms | 4 | 388.324 | +180.95 (0.28) | +190.63 (0.38) | 2376 | 2355 | 1500 | 2000 | 486 | 194 | 62 | 0.00 | 44.2 | 194 |
| gap5ms | 4 | 1390.960 | +906.37 (0.61) | +943.07 (0.85) | 2381 | 2372 | 1500 | 2000 | 351 | 100 | 51 | 0.00 | 43.0 | 54 |
| gap20ms | 4 | 5140.818 | +3619.40 (1.62) | +3765.06 (4.12) | 2387 | 2373 | 1500 | 2000 | 316 | 76 | 48 | 0.00 | 42.5 | 15 |
| spin10us | 4 | 10.923 | -92.10 (0.00) | -91.78 (0.01) | 2389 | 2374 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 42.5 | 0 |
| spin100us | 4 | 101.149 | -26.82 (0.03) | -23.87 (0.06) | 2390 | 2374 | 1500 | 2000 | 303 | 68 | 47 | 0.00 | 42.3 | 0 |
| spin1ms | 4 | 1002.461 | +625.29 (0.31) | +654.30 (0.79) | 2389 | 2375 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 43.0 | 1 |
| spin5ms | 4 | 5007.114 | +3522.67 (1.52) | +3669.22 (4.75) | 2390 | 2376 | 1500 | 2000 | 302 | 67 | 47 | 0.00 | 42.7 | 0 |
| spin20ms | 4 | 20007.218 | +14375.31 (6.10) | +14956.39 (16.68) | 2389 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.6 | 0 |
| null10us | 4 | 4.384 | -96.83 (0.00) | -96.70 (0.00) | 2389 | 2375 | 1500 | 2000 | 306 | 69 | 48 | 0.00 | 42.3 | 2 |
| null100us | 4 | 26.983 | -80.48 (0.01) | -79.69 (0.02) | 2389 | 2374 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 42.3 | 0 |
| null1ms | 4 | 252.435 | +82.64 (0.08) | +89.96 (0.31) | 2389 | 2374 | 1500 | 2000 | 304 | 68 | 47 | 0.00 | 42.5 | 1 |
| null5ms | 4 | 1253.979 | +807.26 (0.38) | +843.91 (1.19) | 2390 | 2375 | 1500 | 2000 | 302 | 66 | 47 | 0.00 | 42.3 | 0 |
| null20ms | 4 | 5004.010 | +3520.42 (1.52) | +3665.84 (4.28) | 2389 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 43.1 | 0 |

![gemm_lp](fig_gemm_lp.png)

The targets' own time after a gap, bursts of 4, against none in the same round. 'Minus spin': time per target minus the spin alone / 4. 'Residual': what bursts of empty kernels with the same spin take beyond 4 empty kernels and the spin alone (the transitions around a spin, per gap). 'Corrected': time per target - time per empty kernel in its bursts + an empty kernel back to back, which removes that residual (assuming the transitions around a target are those around an empty kernel).

| gap | spin us planned | rounds | minus spin us | minus spin vs none % (95%) | residual us per gap | corrected us | corrected vs none % (95%) | block clock MHz | block socket W | block PPT |
|---|---|---|---|---|---|---|---|---|---|---|
| gap10us | 10 | 4 | 138.233 | +0.01 (0.19) | +0.38 | 138.138 | -0.06 (0.19) | 2298 | 796 | 0.00 |
| gap100us | 100 | 4 | 138.120 | -0.07 (0.13) | +0.55 | 137.982 | -0.17 (0.13) | 2324 | 684 | 0.00 |
| gap1ms | 1000 | 4 | 137.709 | -0.37 (0.21) | +1.05 | 137.447 | -0.56 (0.21) | 2376 | 486 | 0.00 |
| gap5ms | 5000 | 4 | 139.182 | +0.70 (0.29) | +2.57 | 138.539 | +0.23 (0.29) | 2381 | 351 | 0.00 |
| gap20ms | 20000 | 4 | 139.013 | +0.58 (0.11) | +2.59 | 138.365 | +0.11 (0.12) | 2387 | 316 | 0.00 |

## read64

64 MiB read.

Run `read64` on 0000:95:00.0 (amd-smi 5): warm-up settled after 170 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| condition | rounds | us per dispatch | vs none % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 4 | 11.753 | baseline | baseline | 2323 | 2290 | 1500 | 2000 | 1003 | 253 | 274 | 0.00 | 45.6 | 5713 |
| empty | 4 | 1.557 | -86.75 (0.04) | -86.38 (0.07) | 2388 | 2374 | 1500 | 2000 | 306 | 70 | 47 | 0.00 | 41.8 | 0 |
| gap10us | 4 | 14.446 | +22.92 (0.47) | +23.83 (0.72) | 2340 | 2313 | 1500 | 2000 | 884 | 221 | 236 | 0.00 | 45.0 | 4648 |
| gap100us | 4 | 37.072 | +215.44 (0.91) | +223.49 (1.72) | 2382 | 2368 | 1500 | 2000 | 533 | 129 | 124 | 0.00 | 43.4 | 1811 |
| gap1ms | 4 | 262.305 | +2131.91 (7.26) | +2196.68 (7.61) | 2390 | 2378 | 1500 | 2000 | 335 | 76 | 58 | 0.00 | 42.9 | 256 |
| gap5ms | 4 | 1262.231 | +10640.12 (35.22) | +10943.38 (60.93) | 2389 | 2374 | 1500 | 2000 | 309 | 68 | 50 | 0.00 | 42.3 | 53 |
| gap20ms | 4 | 5012.261 | +42548.50 (139.56) | +43765.11 (244.37) | 2389 | 2375 | 1500 | 2000 | 304 | 67 | 48 | 0.00 | 42.2 | 13 |
| spin10us | 4 | 10.852 | -7.66 (0.30) | -5.02 (0.52) | 2390 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.5 | 0 |
| spin100us | 4 | 101.066 | +759.95 (2.81) | +784.60 (5.04) | 2390 | 2374 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 41.9 | 0 |
| spin1ms | 4 | 1002.370 | +8429.00 (27.95) | +8673.82 (50.21) | 2390 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.7 | 0 |
| spin5ms | 4 | 5007.018 | +42503.89 (139.68) | +43730.49 (247.15) | 2390 | 2376 | 1500 | 2000 | 300 | 65 | 47 | 0.00 | 42.1 | 0 |
| spin20ms | 4 | 20008.842 | +170151.89 (521.20) | +174991.30 (1081.17) | 2389 | 2374 | 1500 | 2000 | 301 | 66 | 47 | 0.00 | 42.5 | 0 |
| null10us | 4 | 4.361 | -62.89 (0.12) | -61.84 (0.22) | 2389 | 2374 | 1500 | 2000 | 305 | 69 | 47 | 0.00 | 42.1 | 0 |
| null100us | 4 | 26.967 | +129.46 (0.75) | +136.05 (1.26) | 2390 | 2375 | 1500 | 2000 | 301 | 66 | 47 | 0.00 | 41.9 | 0 |
| null1ms | 4 | 252.425 | +2047.84 (7.03) | +2109.47 (12.39) | 2390 | 2375 | 1500 | 2000 | 303 | 67 | 47 | 0.00 | 42.2 | 0 |
| null5ms | 4 | 1253.999 | +10570.07 (34.95) | +10874.73 (59.65) | 2389 | 2375 | 1500 | 2000 | 302 | 67 | 47 | 0.00 | 41.9 | 0 |
| null20ms | 4 | 5004.038 | +42478.53 (139.44) | +43699.28 (242.33) | 2390 | 2375 | 1500 | 2000 | 302 | 67 | 47 | 0.00 | 42.8 | 0 |

![read64](fig_read64.png)

The targets' own time after a gap, bursts of 4, against none in the same round. 'Minus spin': time per target minus the spin alone / 4. 'Residual': what bursts of empty kernels with the same spin take beyond 4 empty kernels and the spin alone (the transitions around a spin, per gap). 'Corrected': time per target - time per empty kernel in its bursts + an empty kernel back to back, which removes that residual (assuming the transitions around a target are those around an empty kernel).

| gap | spin us planned | rounds | minus spin us | minus spin vs none % (95%) | residual us per gap | corrected us | corrected vs none % (95%) | block clock MHz | block socket W | block PPT |
|---|---|---|---|---|---|---|---|---|---|---|
| gap10us | 10 | 4 | 11.733 | -0.17 (0.40) | +0.37 | 11.641 | -0.95 (0.40) | 2340 | 884 | 0.00 |
| gap100us | 100 | 4 | 11.805 | +0.45 (0.28) | +0.58 | 11.661 | -0.78 (0.28) | 2382 | 533 | 0.00 |
| gap1ms | 1000 | 4 | 11.713 | -0.34 (0.27) | +1.10 | 11.437 | -2.68 (0.28) | 2390 | 335 | 0.00 |
| gap5ms | 5000 | 4 | 10.477 | -10.86 (0.30) | +2.75 | 9.789 | -16.71 (0.32) | 2389 | 309 | 0.00 |
| gap20ms | 20000 | 4 | 10.051 | -14.47 (11.46) | +1.08 | 9.781 | -16.78 (0.22) | 2389 | 304 | 0.00 |

