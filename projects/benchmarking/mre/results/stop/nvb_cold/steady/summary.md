# Long runs from a cool GPU

Time per dispatch over back-to-back replays (graphs of at least 4 ms, an event after every replay). Steady: mean over the last 60 s. Offsets: mean over the window against steady. Settling: end of the last 1 s bin more than 0.5% (0.25%) from steady. W, PPT (fraction of ticks at the power limit), clocks and temperatures: means over the steady window (start: first second). %/C: slope against socket temperature.

## Per run

| run | GPU | s | steady us | 50ms-1s % | 1-10s % | 10-60s % | settle 0.5% s | settle 0.25% s | W | limit W | PPT | MHz | slowest XCD MHz | socket C start-end | XCD C | HBM C | %/C | cooled s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb_r0 | 0000:f5:00.0 | 300 | 189.226 | -1.30 | -0.94 | -0.44 | 50 | 218 | 1401 | 1400 | 1.00 | 1657 | 1576 | 45-64 | 62 | 44 | +0.204 | 30 |
| gemm_pb_r1 | 0000:f5:00.0 | 300 | 189.552 | -1.01 | -0.98 | -0.32 | 47 | 241 | 1401 | 1400 | 1.00 | 1658 | 1574 | 45-64 | 61 | 45 | +0.120 | 65 |
| gemm_pb_r2 | 0000:f5:00.0 | 300 | 189.497 | -1.30 | -1.14 | -0.34 | 75 | 241 | 1401 | 1400 | 1.00 | 1658 | 1574 | 45-63 | 61 | 45 | +0.096 | 65 |
| gemm_pb_r3 | 0000:f5:00.0 | 300 | 189.594 | -1.26 | -0.96 | -0.47 | 111 | 224 | 1401 | 1400 | 1.00 | 1658 | 1574 | 45-63 | 61 | 44 | +0.227 | 40 |
| gemm_lp_r0 | 0000:f5:00.0 | 300 | 139.017 | +0.00 | +0.03 | -0.03 | 0 | 228 | 808 | 1400 | 0.00 | 2273 | 2236 | 41-47 | 41 | 36 | -0.098 | 49 |

## Per kernel and GPU (mean over runs; spread: min to max)

| kernel | GPU | runs | steady us | spread % | 50ms-1s % | 1-10s % | 10-60s % | settle 0.5% s | settle 0.25% s | W | PPT | %/C |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | 0000:f5:00.0 | 4 | 189.467 | 0.19 | -1.22 | -1.01 | -0.39 | 71 | 231 | 1401 | 1.00 | +0.162 |
| gemm_lp | 0000:f5:00.0 | 1 | 139.017 | 0.00 | +0.00 | +0.03 | -0.03 | 0 | 228 | 808 | 0.00 | -0.098 |
