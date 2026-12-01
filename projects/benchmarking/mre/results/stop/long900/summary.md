# Long runs from a cool GPU

Time per dispatch over back-to-back replays (graphs of at least 4 ms, an event after every replay). Steady: mean over the last 60 s. Offsets: mean over the window against steady. Settling: end of the last 1 s bin more than 0.5% (0.25%) from steady. W, PPT (fraction of ticks at the power limit), clocks and temperatures: means over the steady window (start: first second). %/C: slope against socket temperature.

## Per run

| run | GPU | s | steady us | 50ms-1s % | 1-10s % | 10-60s % | settle 0.5% s | settle 0.25% s | W | limit W | PPT | MHz | slowest XCD MHz | socket C start-end | XCD C | HBM C | %/C | cooled s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb_r0 | 0000:f5:00.0 | 900 | 189.327 | -1.35 | -0.88 | -0.40 | 647 | 834 | 1401 | 1400 | 1.00 | 1657 | 1575 | 46-64 | 62 | 45 | +0.081 | 50 |
| gemm_pb_r1 | 0000:f5:00.0 | 900 | 189.227 | -0.98 | -0.87 | -0.45 | 576 | 841 | 1401 | 1400 | 1.00 | 1657 | 1576 | 45-63 | 61 | 44 | +0.123 | 66 |
| gemm_short_pb_r0 | 0000:f5:00.0 | 900 | 32.508 | -0.78 | -0.60 | -0.33 | 243 | 730 | 1379 | 1400 | 0.78 | 1897 | 1802 | 44-61 | 59 | 48 | +0.166 | 30 |
| gemm_short_pb_r1 | 0000:f5:00.0 | 900 | 32.608 | -0.75 | -0.60 | -0.35 | 9 | 832 | 1376 | 1400 | 0.78 | 1899 | 1804 | 44-60 | 58 | 48 | +0.119 | 69 |
| skinny64_nt_r0 | 0000:f5:00.0 | 900 | 179.748 | -0.38 | -0.41 | -0.50 | 431 | 840 | 1367 | 1400 | 0.60 | 2321 | 2305 | 43-54 | 53 | 64 | +0.186 | 44 |
| skinny64_nt_r1 | 0000:f5:00.0 | 900 | 180.071 | -0.14 | -0.35 | -0.35 | 790 | 841 | 1365 | 1400 | 0.57 | 2327 | 2311 | 42-53 | 52 | 63 | +0.155 | 68 |
| read64_r0 | 0000:f5:00.0 | 900 | 11.778 | -1.15 | -0.98 | -0.48 | 654 | 829 | 1011 | 1400 | 0.00 | 2316 | 2246 | 41-48 | 39 | 58 | NaN | 65 |
| read64_r1 | 0000:f5:00.0 | 900 | 11.797 | -1.23 | -0.98 | -0.79 | 781 | 810 | 1008 | 1400 | 0.00 | 2319 | 2241 | 41-48 | 39 | 55 | -0.613 | 58 |

## Per kernel and GPU (mean over runs; spread: min to max)

| kernel | GPU | runs | steady us | spread % | 50ms-1s % | 1-10s % | 10-60s % | settle 0.5% s | settle 0.25% s | W | PPT | %/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | 0000:f5:00.0 | 2 | 189.277 | 0.05 | -1.16 | -0.88 | -0.43 | 612 | 838 | 1401 | 1.00 | +0.102 |
| gemm_short_pb | 0000:f5:00.0 | 2 | 32.558 | 0.31 | -0.77 | -0.60 | -0.34 | 126 | 781 | 1377 | 0.78 | +0.142 |
| skinny64_nt | 0000:f5:00.0 | 2 | 179.910 | 0.18 | -0.26 | -0.38 | -0.43 | 610 | 840 | 1366 | 0.59 | +0.171 |
| read64 | 0000:f5:00.0 | 2 | 11.788 | 0.16 | -1.19 | -0.98 | -0.63 | 718 | 820 | 1010 | 0.00 | -0.613 |
