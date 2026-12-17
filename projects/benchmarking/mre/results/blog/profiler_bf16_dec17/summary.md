# Timing with a profiler attached (MI355X)

One process per method, each warmed up uninstrumented (rocprofv3 region closed) to the stopping test, then 4 measured blocks of 5 s of the kernel's 4 ms graph with an event after every replay. 'event us': the event time per dispatch over the measured blocks (tool active for part of each, see the method). 'tool us': the per-dispatch duration in the kernel trace that came with the tool. 'gap': the trace's median time from one traced dispatch's end to the next one's start. Clock, power and PPT: over the measured blocks, and over the stretches the tool was recording.

## read64

64 MiB read.

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | read64_recipe_r0 | 11.732 | +0.00 | NaN / NaN | NaN | 0 | NaN | 2331 / NaN | 1014 / NaN | 0.00 / NaN | 20 |
| trace | read64_trace_r0 | 11.733 | +0.00 | 11.640 / 11.713 | -0.17 | 682176 | 0.0 | 2331 / 2331 | 1010 / 1010 | 0.00 / 0.00 | 20 |
| pmc1 | read64_pmc1_r0 | 55.152 | +370.09 | 12.120 / 12.165 | +3.69 | 290400 | 43.9 | 2392 / 2392 | 461 / 458 | 0.00 / 0.00 | 20 |
| pmc8 | read64_pmc8_r0 | 94.696 | +707.14 | 12.080 / 12.159 | +3.64 | 169664 | 85.1 | 2398 / 2399 | 397 / 393 | 0.00 / 0.00 | 20 |
| att | read64_att_r0 | 11.713 | -0.17 | 11.560 / 11.595 | -1.17 | 40 | 0.0 | 2335 / 2334 | 1014 / 1039 | 0.00 / 0.00 | 20 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: read64_att_r0 12.45 us

## gemm_pb_bf16

GEMM 4096x4096x8192, 256x256 tile (power-bound), BF16.

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | gemm_pb_bf16_recipe_r0 | 174.519 | +0.00 | NaN / NaN | NaN | 0 | NaN | 1796 / NaN | 1401 / NaN | 1.00 / NaN | 75 |
| trace | gemm_pb_bf16_trace_r0 | 174.393 | -0.07 | 173.842 / 174.099 | -0.24 | 45888 | 0.0 | 1797 / 1797 | 1401 / 1401 | 1.00 / 1.00 | 70 |
| pmc1 | gemm_pb_bf16_pmc1_r0 | 207.421 | +18.85 | 165.162 / 165.467 | -5.19 | 77120 | 42.0 | 2017 / 2018 | 1338 / 1337 | 0.52 / 0.52 | 75 |
| pmc8 | gemm_pb_bf16_pmc8_r0 | 249.993 | +43.25 | 166.042 / 166.150 | -4.80 | 64064 | 86.0 | 2083 / 2085 | 1172 / 1170 | 0.12 / 0.12 | 70 |
| att | gemm_pb_bf16_att_r0 | 174.460 | -0.03 | 178.062 / 176.755 | +1.28 | 40 | 0.0 | 1797 / 1800 | 1401 / 1435 | 1.00 / 1.00 | 75 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: gemm_pb_bf16_att_r0 177.68 us

## gemm_lp_bf16

GEMM 2048x2048x8192, 256x256 tile (64 tiles), BF16.

| method | run | event us | vs recipe % | tool us (median / mean) | tool vs recipe % | dispatches traced | gap us | clock MHz blocks / traced | socket W blocks / traced | PPT blocks / traced | warm-up s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| recipe | gemm_lp_bf16_recipe_r0 | 137.388 | +0.00 | NaN / NaN | NaN | 0 | NaN | 2315 / NaN | 765 / NaN | 0.00 / NaN | 20 |
| trace | gemm_lp_bf16_trace_r0 | 136.686 | -0.51 | 136.482 / 136.642 | -0.54 | 58368 | 0.0 | 2316 / 2316 | 768 / 768 | 0.00 / 0.00 | 20 |
| pmc1 | gemm_lp_bf16_pmc1_r0 | 178.952 | +30.25 | 137.521 / 137.764 | +0.27 | 89472 | 42.2 | 2343 / 2344 | 666 / 664 | 0.00 / 0.00 | 20 |
| pmc8 | gemm_lp_bf16_pmc8_r0 | 217.846 | +58.56 | 137.241 / 137.474 | +0.06 | 73472 | 81.9 | 2360 / 2361 | 604 / 600 | 0.00 / 0.00 | 20 |
| att | gemm_lp_bf16_att_r0 | 137.390 | +0.00 | 137.062 / 137.306 | -0.06 | 40 | 0.0 | 2316 / 2318 | 768 / 774 | 0.00 / 0.00 | 20 |

ATT: the event time of the one traced replay of 10 dispatches, per dispatch: gemm_lp_bf16_att_r0 138.16 us

