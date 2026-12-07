# Timing with a profiler attached (MI355X)

One process per method, each warmed up uninstrumented (rocprofv3 region closed) to the stopping test, then 4 measured blocks of 5 s of the kernel's 4 ms graph with an event after every replay. 'event us': the event time per dispatch over the measured blocks (tool active for part of each, see the method). 'tool us': the per-dispatch duration in the kernel trace that came with the tool. 'gap': the trace's median time from one traced dispatch's end to the next one's start. Clock, power and PPT: over the measured blocks, and over the stretches the tool was recording.

## gemm_pb

GEMM 4096x4096x8192, 256x256 tile (power-bound).

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | gemm_pb_recipe_r0 | 185.250 | +0.00 | NaN / NaN | NaN | 0 | NaN | 1681 / NaN | 1401 / NaN | 1.00 / NaN | 75 |
| trace | gemm_pb_trace_r0 | 184.979 | -0.15 | 184.521 / 184.710 | -0.29 | 43232 | 0.0 | 1684 / 1684 | 1401 / 1401 | 1.00 / 1.00 | 100 |
| pmc1 | gemm_pb_pmc1_r0 | 210.886 | +13.84 | 167.962 / 169.420 | -8.55 | 75872 | 41.6 | 1949 / 1951 | 1385 / 1385 | 0.85 / 0.85 | 80 |
| pmc8 | gemm_pb_pmc8_r0 | 238.682 | +28.84 | 165.961 / 166.212 | -10.28 | 67104 | 71.4 | 2047 / 2050 | 1303 / 1302 | 0.44 / 0.44 | 70 |
| att | gemm_pb_att_r0 | 185.182 | -0.04 | 186.442 / 186.937 | +0.91 | 40 | 0.0 | 1681 / 1685 | 1401 / 1376 | 1.00 / 1.00 | 85 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: gemm_pb_att_r0 187.89 us

## gemm_lp

GEMM 2048x2048x8192, 256x256 tile (64 tiles).

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | gemm_lp_recipe_r0 | 138.091 | +0.00 | NaN / NaN | NaN | 0 | NaN | 2297 / NaN | 799 / NaN | 0.00 / NaN | 20 |
| trace | gemm_lp_trace_r0 | 138.127 | +0.03 | 137.881 / 138.070 | -0.02 | 57856 | 0.0 | 2300 / 2300 | 799 / 800 | 0.00 / 0.00 | 20 |
| pmc1 | gemm_lp_pmc1_r0 | 178.750 | +29.44 | 138.441 / 138.572 | +0.35 | 89472 | 41.2 | 2330 / 2331 | 697 / 695 | 0.00 / 0.00 | 20 |
| pmc8 | gemm_lp_pmc8_r0 | 212.207 | +53.67 | 138.241 / 138.347 | +0.19 | 75648 | 74.9 | 2344 / 2345 | 636 / 631 | 0.00 / 0.00 | 20 |
| att | gemm_lp_att_r0 | 138.032 | -0.04 | 137.381 / 137.420 | -0.49 | 40 | 0.0 | 2304 / 2308 | 802 / 793 | 0.00 / 0.00 | 20 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: gemm_lp_att_r0 138.28 us

## read64

64 MiB read.

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | read64_recipe_r0 | 11.745 | +0.00 | NaN / NaN | NaN | 0 | NaN | 2325 / NaN | 1014 / NaN | 0.00 / NaN | 20 |
| trace | read64_trace_r0 | 11.744 | -0.01 | 11.640 / 11.723 | -0.19 | 680768 | 0.0 | 2324 / 2324 | 1012 / 1012 | 0.00 / 0.00 | 20 |
| pmc1 | read64_pmc1_r0 | 54.381 | +363.00 | 12.080 / 12.177 | +3.68 | 293568 | 43.1 | 2387 / 2387 | 464 / 461 | 0.00 / 0.00 | 20 |
| pmc8 | read64_pmc8_r0 | 89.125 | +658.82 | 12.120 / 12.210 | +3.96 | 180928 | 78.4 | 2393 / 2393 | 405 / 401 | 0.00 / 0.00 | 30 |
| att | read64_att_r0 | 11.700 | -0.38 | 11.500 / 11.591 | -1.31 | 40 | 0.0 | 2323 / NaN | 1020 / NaN | 0.00 / NaN | 20 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: read64_att_r0 12.45 us

## skinny64

GEMM M=64, N=65536, K=8192, 64x256 tile.

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | skinny64_recipe_r0 | 199.533 | +0.00 | NaN / NaN | NaN | 0 | NaN | 2387 / NaN | 1297 / NaN | 0.12 / NaN | 20 |
| trace | skinny64_trace_r0 | 199.613 | +0.04 | 199.202 / 199.577 | +0.02 | 40960 | 0.0 | 2387 / 2387 | 1298 / 1298 | 0.13 / 0.13 | 20 |
| att | skinny64_att_r0 | 199.404 | -0.06 | 199.021 / 199.926 | +0.20 | 40 | 0.0 | 2386 / 2382 | 1301 / 1309 | 0.13 / 0.11 | 20 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: skinny64_att_r0 200.78 us

## Runs that did not finish

Each has its log in `logs/`. skinny64 (a 1,024-dispatch ring of 34 GiB) under `--pmc`, with 8 counters and with 1: no progress for 18 and 10 minutes, still before the measurement (no firmware samples yet), the GPU busy at about idle power; killed. Every other kernel here has a 32-dispatch ring and ran.

- `skinny64_pmc1_r0`
- `skinny64_pmc8_r0`

