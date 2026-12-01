# nvbench cold mode against steady state (MI355X, GPU A)

Cold mode: per sample, a read flush of F bytes (cached loads), synchronize, the blocking kernel, then one launch between a start and a stop event, release, synchronize (nvbench `measure_cold` with a read instead of its L2-sized memset). One set of buffers, as in nvbench. F = 1 GiB unless stated. Steady: `stop_long.py`, graphs of at least 4 ms over rotating sets, the mean over the last 60 s of 300 s from a cool GPU. Times in us per dispatch; TFLOP/s = 2MNK / time.

## Steady-state reference (same session)

| run | us | TFLOP/s | first 60 s us | W | PPT | slowest XCD MHz | socket C |
|---|---|---|---|---|---|---|---|
| gemm_lp_r0 | 139.02 | 494 | 138.98 | 808 | 0.00 | 2236 | 47.3 |
| gemm_pb_r0 | 189.23 | 1453 | 188.24 | 1401 | 1.00 | 1576 | 63.9 |
| gemm_pb_r1 | 189.55 | 1450 | 188.74 | 1401 | 1.00 | 1574 | 63.6 |
| gemm_pb_r2 | 189.50 | 1451 | 188.60 | 1401 | 1.00 | 1574 | 63.5 |
| gemm_pb_r3 | 189.59 | 1450 | 188.54 | 1401 | 1.00 | 1574 | 62.9 |

## Cold-mode runs

sd: SD of single samples; 1 s: SD of 1 s means; drift: mean after 15 s against the first 15 s; first 100: the first 100 samples against the run's mean. nvbench: where its stdrel criterion stops and the mean it reports. HBM/exp: firmware HBM bytes per sample over (F + the kernel's bytes); 1.00 means flush and kernel both came from HBM. Period: one sample, host time.

| run | samples | us | TFLOP/s | vs steady % | sd % | 1 s % | drift % | first 100 % | nvbench stop | nvbench us | nvbench vs steady % | W | PPT | slowest XCD MHz | socket C | HBM/exp | period us | timeouts |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cold_gemm_lp_r0 | 159908 | 141.01 | 487 | +1.43 | 0.76 | 0.093 | +0.15 | -0.51 | 3552 (1.33 s, noise stable) | 140.77 | +1.26 | 858 | 0.00 | 2307 | 46.6 | 1.000 | 375 | 0 |
| cold_gemm_lp_r1 | 159706 | 141.54 | 486 | +1.81 | 0.77 | 0.088 | +0.05 | -0.62 | 3552 (1.33 s, noise stable) | 141.37 | +1.69 | 858 | 0.00 | 2306 | 46.6 | 1.000 | 375 | 0 |
| cold_gemm_lp_r2 | 160179 | 141.09 | 487 | +1.49 | 0.80 | 0.095 | +0.10 | -0.67 | 3552 (1.33 s, noise stable) | 140.87 | +1.33 | 859 | 0.00 | 2307 | 46.8 | 1.000 | 374 | 0 |
| cold_gemm_pb_r0 | 144227 | 179.08 | 1535 | -5.48 | 0.52 | 0.115 | -0.11 | +2.27 | 2800 (1.17 s, noise stable) | 179.04 | -5.51 | 1230 | 0.14 | 2114 | 52.2 | 1.000 | 416 | 0 |
| cold_gemm_pb_r1 | 144324 | 178.84 | 1537 | -5.61 | 0.49 | 0.286 | -0.08 | +1.14 | 2800 (1.16 s, noise stable) | 178.68 | -5.69 | 1229 | 0.14 | 2123 | 52.0 | 1.000 | 415 | 0 |
| cold_gemm_pb_r2 | 143922 | 179.10 | 1535 | -5.47 | 0.49 | 0.048 | -0.07 | +1.63 | 2800 (1.17 s, noise stable) | 179.13 | -5.45 | 1229 | 0.15 | 2122 | 52.1 | 1.000 | 416 | 0 |
| cold_gemm_pb_r3 | 143994 | 179.42 | 1532 | -5.30 | 0.50 | 0.070 | -0.12 | +1.51 | 2800 (1.17 s, noise stable) | 179.57 | -5.22 | 1227 | 0.15 | 2121 | 52.1 | 1.000 | 416 | 0 |
| cold_gemm_pb_r4 | 144182 | 178.97 | 1536 | -5.54 | 0.52 | 0.228 | -0.14 | +1.67 | 2800 (1.17 s, noise stable) | 178.66 | -5.70 | 1225 | 0.13 | 2101 | 51.6 | 1.000 | 416 | 0 |
| cold_gemm_pb_r5 | 144047 | 179.25 | 1534 | -5.39 | 0.48 | 0.221 | -0.06 | +1.41 | 2800 (1.17 s, noise stable) | 179.44 | -5.29 | 1226 | 0.14 | 2114 | 52.0 | 1.000 | 416 | 0 |
| empty | 42906 | 6.15 | - | NaN | 9.23 | 0.070 | NaN | +0.55 | 42906 (10.00 s, end) | 6.15 | NaN | 896 | 0.00 | 2376 | 45.3 | 1.000 | 232 | 0 |
| preheat_r0 | 144138 | 178.71 | 1538 | -5.68 | 0.49 | 0.064 | +0.07 | -0.09 | 2804 (1.17 s, noise) | 178.33 | -5.88 | 1232 | 0.14 | 2124 | 53.1 | 1.000 | 416 | 0 |
| preheat_r1 | 144411 | 178.56 | 1539 | -5.76 | 0.58 | 0.285 | -0.25 | -0.44 | 2808 (1.17 s, noise) | 178.11 | -5.99 | 1231 | 0.14 | 2092 | 53.1 | 1.000 | 415 | 0 |
| preheat_r2 | 144151 | 178.61 | 1539 | -5.73 | 0.50 | 0.102 | +0.09 | -0.30 | 2816 (1.17 s, noise stable) | 178.16 | -5.97 | 1238 | 0.16 | 2125 | 53.4 | 1.000 | 416 | 0 |
| trace | 45896 | 180.18 | 1526 | -4.90 | 0.43 | 0.108 | -0.16 | +1.62 | 2784 (1.21 s, noise stable) | 180.54 | -4.71 | 1179 | 0.10 | 2136 | 49.6 | 1.000 | 434 | 0 |

## Each condition across processes

Mean of the per-process values; spread: (max - min) / mean over the processes. vs steady: against the mean of the same kernel's steady runs.

| kernel | condition | processes | us | TFLOP/s | spread % | vs steady % |
|---|---|---|---|---|---|---|
| gemm_pb | steady | 4 | 189.47 | 1451 | 0.19 | +0.00 |
| gemm_pb | cold, from cool: whole 60 s | 6 | 179.11 | 1535 | 0.33 | -5.47 |
| gemm_pb | cold, from cool: nvbench stdrel | 6 | 179.09 | 1535 | 0.51 | -5.48 |
| gemm_pb | cold, after preheat: whole 60 s | 3 | 178.63 | 1539 | 0.08 | -5.72 |
| gemm_pb | cold, after preheat: nvbench stdrel | 3 | 178.20 | 1543 | 0.12 | -5.95 |
| gemm_lp | steady | 1 | 139.02 | 494 | NaN | +0.00 |
| gemm_lp | cold, from cool: whole 60 s | 3 | 141.21 | 487 | 0.38 | +1.58 |
| gemm_lp | cold, from cool: nvbench stdrel | 3 | 141.00 | 487 | 0.42 | +1.43 |

## What the event pair adds

- **Empty kernel, cold mode:** the event pair reads 6.00 us (median; mean 6.15 us, sd 9.2%). That is the floor of a single timed launch.
- **`gemm_pb` under rocprofv3 --kernel-trace:** the trace's duration is 175.68 us (median), the event pair 180.12 us; the pair reads 4.40 us longer (median of the per-sample differences). The traced run's mean is 180.18 us, -4.90% against steady.

## Flush size (in one process, shuffled 5 s blocks)

Mean over the 3 processes of each size's block means. vs 1 GiB: against the 1 GiB flush in the same processes. HBM/exp: firmware HBM bytes per sample over (F + the kernel's bytes).

| flush | us | vs 1 GiB % (range) | HBM/exp | W | PPT | slowest XCD MHz | period us |
|---|---|---|---|---|---|---|---|
| none | 177.96 | -0.43 (-0.68 to -0.25) | 0.163 | 1291 | 0.43 | 1836 | 220 |
| 4 MiB | 178.30 | -0.25 (-0.43 to -0.06) | 0.158 | 1253 | 0.17 | 1883 | 238 |
| 256 MiB | 178.87 | +0.07 (-0.10 to +0.33) | 0.996 | 1271 | 0.31 | 1969 | 285 |
| 512 MiB | 178.67 | -0.04 (-0.20 to +0.14) | 1.000 | 1238 | 0.30 | 2031 | 329 |
| 1024 MiB | 178.74 | +0.00 (+0.00 to +0.00) | 1.000 | 1234 | 0.15 | 2106 | 415 |
