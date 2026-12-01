# Numbers behind stopping_method.md

Written by `mre/stop_story.py`; figures in `stopping_method_figures/`.

## Stage 1: one run, steady part

| kernel | run | replay SD % | lag 1 | lag 1 s (1 s means) | SD 1 s % | indep. 1 s % | SD 10 s % | indep. 10 s % | SD 33 s % | 10 s: effective / replays | cycle s | cycle share % | r with clock | block s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | repeat/gemm_pb_p0_r2 | 1.092 | +0.09 | +0.36 | 0.099 | 0.073 | 0.048 | 0.0232 | 0.019 | 517 / 2224 | 33.4 | 17 | -0.92 | 10 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r4 | 0.912 | -0.03 | +0.12 | 0.066 | 0.059 | 0.025 | 0.0188 | 0.017 | 1378 / 2352 | 10.0 | 6 | -0.62 | 10 |
| skinny64_nt | repeat/skinny64_nt_p0_r3 | 1.039 | +0.02 | +0.54 | 0.129 | 0.068 | 0.091 | 0.0217 | 0.087 | 129 / 2303 | 113.3 | 7 | +0.17 | 10 |
| read64 | repeat/read64_p0_r4 | 0.584 | +0.36 | +0.79 | 0.289 | 0.037 | 0.242 | 0.0117 | 0.210 | 6 / 2488 | 293.6 | 22 | +0.04 | 10 |
| read1g | repeat/read1g_p0_r1 | 0.541 | +0.03 | +0.27 | 0.079 | 0.035 | 0.038 | 0.0111 | 0.024 | 204 / 2397 | 252.3 | 4 | -0.07 | 10 |
| gemm_short | repeat/gemm_short_p0_r0 | 0.513 | +0.05 | +0.46 | 0.070 | 0.034 | 0.039 | 0.0106 | 0.018 | 173 / 2339 | 33.4 | 19 | +0.00 | 10 |

Thinning (SD of 10 s means, %, random fraction kept):

| kernel | 1 | 0.5 | 0.2 | 0.1 | 0.05 | 0.02 | 0.01 | 0.005 |
|---|---|---|---|---|---|---|---|---|
| gemm_pb | 0.0480 | 0.0538 | 0.0680 | 0.0855 | 0.1141 | 0.1755 | 0.2344 | 0.3605 |
| gemm_short_pb | 0.0246 | 0.0304 | 0.0437 | 0.0625 | 0.0834 | 0.1380 | 0.1927 | 0.2781 |
| skinny64_nt | 0.0914 | 0.0941 | 0.1001 | 0.1124 | 0.1339 | 0.1839 | 0.2443 | 0.3249 |
| read64 | 0.2425 | 0.2429 | 0.2428 | 0.2446 | 0.2453 | 0.2516 | 0.2644 | 0.2729 |
| read1g | 0.0379 | 0.0390 | 0.0443 | 0.0505 | 0.0608 | 0.0856 | 0.1141 | 0.1282 |
| gemm_short | 0.0390 | 0.0405 | 0.0451 | 0.0508 | 0.0582 | 0.0869 | 0.0996 | 0.1258 |

## Stage 1: the strongest cycle in every cold run

| kernel | run | steady s | period s | share % |
|---|---|---|---|---|
| gemm_pb | repeat/gemm_pb_p0_r0 | 600 | 33.4 | 24 |
| gemm_pb | repeat/gemm_pb_p0_r1 | 600 | 33.4 | 25 |
| gemm_pb | repeat/gemm_pb_p0_r2 | 600 | 33.4 | 17 |
| gemm_pb | repeat/gemm_pb_p0_r3 | 600 | 33.4 | 19 |
| gemm_pb | repeat/gemm_pb_p0_r4 | 600 | 33.4 | 18 |
| gemm_pb | long900/gemm_pb_r0 | 600 | 33.4 | 41 |
| gemm_pb | long900/gemm_pb_r1 | 600 | 33.4 | 34 |
| gemm_pb | long/gemm_pb_r0 | 180 | 33.9 | 22 |
| gemm_pb | long/gemm_pb_r1 | 180 | 33.7 | 39 |
| gemm_pb | long/gemm_pb_r2 | 180 | 33.7 | 38 |
| gemm_pb | long/gemm_pb_r3 | 180 | 33.4 | 22 |
| gemm_pb | start/alone/gemm_pb_b2b_bf5_p0 | 180 | 33.1 | 55 |
| gemm_pb | start/alone/gemm_pb_b2b_bf5_p1 | 180 | 33.1 | 50 |
| gemm_pb | start/alone/gemm_pb_b2b_bf5_p2 | 180 | 33.4 | 48 |
| gemm_pb | start/alone/gemm_pb_b2b_bf5_p3 | 180 | 33.1 | 43 |
| gemm_pb | start/alone/gemm_pb_cold_bf5_p0 | 180 | 33.1 | 38 |
| gemm_pb | start/alone/gemm_pb_cold_bf5_p1 | 180 | 33.1 | 49 |
| gemm_pb | start/alone/gemm_pb_cold_bf5_p2 | 180 | 33.1 | 41 |
| gemm_pb | start/alone/gemm_pb_cold_bf5_p3 | 180 | 33.4 | 48 |
| gemm_pb | start/busy/gemm_pb_b2b_b15_p0 | 180 | 90.0 | 5 |
| gemm_pb | start/busy/gemm_pb_b2b_b15_p1 | 180 | 65.9 | 6 |
| gemm_pb | start/busy/gemm_pb_b2b_b15_p2 | 180 | 54.2 | 6 |
| gemm_pb | start/busy/gemm_pb_b2b_b15_p3 | 180 | 5.0 | 8 |
| gemm_pb | start/busy/gemm_pb_b2b_b75_p0 | 180 | 33.1 | 55 |
| gemm_pb | start/busy/gemm_pb_b2b_b75_p1 | 180 | 33.1 | 39 |
| gemm_pb | start/busy/gemm_pb_b2b_b75_p2 | 180 | 33.4 | 56 |
| gemm_pb | start/busy/gemm_pb_b2b_b75_p3 | 180 | 33.7 | 51 |
| gemm_pb | start/busy/gemm_pb_b2b_b95_p0 | 180 | 33.7 | 20 |
| gemm_pb | start/busy/gemm_pb_b2b_b95_p1 | 180 | 11.1 | 24 |
| gemm_pb | start/busy/gemm_pb_b2b_b95_p2 | 180 | 33.7 | 29 |
| gemm_pb | start/busy/gemm_pb_b2b_b95_p3 | 180 | 11.0 | 17 |
| gemm_pb | start/busy/gemm_pb_b2b_bf5_p0 | 180 | 33.4 | 32 |
| gemm_pb | start/busy/gemm_pb_b2b_bf5_p1 | 180 | 33.1 | 23 |
| gemm_pb | start/busy/gemm_pb_b2b_bf5_p2 | 180 | 33.1 | 38 |
| gemm_pb | start/busy/gemm_pb_b2b_bf5_p3 | 180 | 16.7 | 9 |
| gemm_pb | start/busy/gemm_pb_cold_b15_p0 | 180 | 33.1 | 10 |
| gemm_pb | start/busy/gemm_pb_cold_b15_p1 | 180 | 5.9 | 5 |
| gemm_pb | start/busy/gemm_pb_cold_b15_p2 | 180 | 10.0 | 7 |
| gemm_pb | start/busy/gemm_pb_cold_b15_p3 | 180 | 33.9 | 11 |
| gemm_pb | start/busy/gemm_pb_cold_b75_p0 | 180 | 33.7 | 43 |
| gemm_pb | start/busy/gemm_pb_cold_b75_p1 | 180 | 33.7 | 46 |
| gemm_pb | start/busy/gemm_pb_cold_b75_p2 | 180 | 33.1 | 38 |
| gemm_pb | start/busy/gemm_pb_cold_b75_p3 | 180 | 33.1 | 56 |
| gemm_pb | start/busy/gemm_pb_cold_b95_p0 | 180 | 33.1 | 25 |
| gemm_pb | start/busy/gemm_pb_cold_b95_p1 | 180 | 11.0 | 20 |
| gemm_pb | start/busy/gemm_pb_cold_b95_p2 | 180 | 11.1 | 25 |
| gemm_pb | start/busy/gemm_pb_cold_b95_p3 | 180 | 33.1 | 26 |
| gemm_pb | start/busy/gemm_pb_cold_bf5_p0 | 180 | 16.7 | 16 |
| gemm_pb | start/busy/gemm_pb_cold_bf5_p1 | 180 | 34.5 | 17 |
| gemm_pb | start/busy/gemm_pb_cold_bf5_p2 | 180 | 33.1 | 30 |
| gemm_pb | start/busy/gemm_pb_cold_bf5_p3 | 180 | 33.7 | 38 |
| gemm_lp | long/gemm_lp_r0 | 180 | 33.1 | 60 |
| gemm_lp | long/gemm_lp_r1 | 180 | 32.9 | 72 |
| gemm_lp | long/gemm_lp_r2 | 180 | 33.1 | 67 |
| gemm_lp | long/gemm_lp_r3 | 180 | 33.7 | 57 |
| gemm_short | repeat/gemm_short_p0_r0 | 600 | 33.4 | 19 |
| gemm_short | repeat/gemm_short_p0_r1 | 600 | 33.4 | 23 |
| gemm_short | repeat/gemm_short_p0_r2 | 600 | 33.4 | 15 |
| gemm_short | repeat/gemm_short_p0_r3 | 600 | 33.4 | 12 |
| gemm_short | repeat/gemm_short_p0_r4 | 600 | 33.4 | 12 |
| gemm_short | long/gemm_short_r0 | 180 | 33.4 | 33 |
| gemm_short | long/gemm_short_r1 | 180 | 33.4 | 31 |
| gemm_short | long/gemm_short_r2 | 180 | 32.6 | 30 |
| gemm_short | long/gemm_short_r3 | 180 | 33.7 | 27 |
| skinny64 | long/skinny64_r0 | 180 | 48.6 | 12 |
| skinny64 | long/skinny64_r1 | 180 | 81.3 | 13 |
| skinny64 | long/skinny64_r2 | 180 | 72.3 | 14 |
| skinny64 | long/skinny64_r3 | 180 | 39.1 | 5 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r0 | 600 | 10.0 | 5 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r1 | 600 | 9.9 | 5 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r2 | 600 | 16.9 | 2 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r3 | 600 | 10.0 | 5 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r4 | 600 | 10.0 | 6 |
| gemm_short_pb | long900/gemm_short_pb_r0 | 600 | 33.4 | 14 |
| gemm_short_pb | long900/gemm_short_pb_r1 | 600 | 33.4 | 9 |
| gemm_short_pb | long/gemm_short_pb_r0 | 180 | 33.4 | 36 |
| gemm_short_pb | long/gemm_short_pb_r1 | 180 | 9.9 | 11 |
| gemm_short_pb | long/gemm_short_pb_r2 | 180 | 33.4 | 32 |
| gemm_short_pb | long/gemm_short_pb_r3 | 180 | 16.9 | 13 |
| gemm_short_pb | start/alone/gemm_short_pb_b2b_bf5_p0 | 180 | 33.4 | 10 |
| gemm_short_pb | start/alone/gemm_short_pb_b2b_bf5_p1 | 180 | 33.7 | 15 |
| gemm_short_pb | start/alone/gemm_short_pb_b2b_bf5_p2 | 180 | 8.4 | 8 |
| gemm_short_pb | start/alone/gemm_short_pb_b2b_bf5_p3 | 180 | 33.1 | 22 |
| gemm_short_pb | start/alone/gemm_short_pb_cold_bf5_p0 | 180 | 10.1 | 6 |
| gemm_short_pb | start/alone/gemm_short_pb_cold_bf5_p1 | 180 | 32.1 | 11 |
| gemm_short_pb | start/alone/gemm_short_pb_cold_bf5_p2 | 180 | 10.0 | 9 |
| gemm_short_pb | start/alone/gemm_short_pb_cold_bf5_p3 | 180 | 16.8 | 12 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b15_p0 | 180 | 10.0 | 6 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b15_p1 | 180 | 63.8 | 11 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b15_p2 | 180 | 90.0 | 10 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b15_p3 | 180 | 9.7 | 5 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b75_p0 | 180 | 76.4 | 21 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b75_p1 | 180 | 32.9 | 33 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b75_p2 | 180 | 33.7 | 33 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b75_p3 | 180 | 33.1 | 43 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b95_p0 | 180 | 10.0 | 9 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b95_p1 | 180 | 33.7 | 19 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b95_p2 | 180 | 19.5 | 4 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_b95_p3 | 180 | 32.1 | 6 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_bf5_p0 | 180 | 34.2 | 10 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_bf5_p1 | 180 | 5.0 | 6 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_bf5_p2 | 180 | 47.8 | 12 |
| gemm_short_pb | start/busy/gemm_short_pb_b2b_bf5_p3 | 180 | 5.0 | 10 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b15_p0 | 180 | 5.0 | 9 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b15_p1 | 180 | 65.4 | 4 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b15_p2 | 180 | 68.0 | 7 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b15_p3 | 180 | 5.0 | 7 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b75_p0 | 180 | 90.0 | 11 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b75_p1 | 180 | 66.4 | 9 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b75_p2 | 180 | 90.0 | 14 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b75_p3 | 180 | 8.3 | 6 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b95_p0 | 180 | 5.1 | 8 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b95_p1 | 180 | 5.0 | 9 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b95_p2 | 180 | 10.9 | 7 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_b95_p3 | 180 | 34.7 | 9 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_bf5_p0 | 180 | 35.6 | 11 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_bf5_p1 | 180 | 33.1 | 17 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_bf5_p2 | 180 | 34.5 | 7 |
| gemm_short_pb | start/busy/gemm_short_pb_cold_bf5_p3 | 180 | 10.0 | 7 |
| skinny64_nt | repeat/skinny64_nt_p0_r0 | 600 | 221.6 | 25 |
| skinny64_nt | repeat/skinny64_nt_p0_r1 | 600 | 300.0 | 13 |
| skinny64_nt | repeat/skinny64_nt_p0_r2 | 600 | 275.1 | 21 |
| skinny64_nt | repeat/skinny64_nt_p0_r3 | 600 | 113.3 | 7 |
| skinny64_nt | repeat/skinny64_nt_p0_r4 | 600 | 136.2 | 22 |
| skinny64_nt | long900/skinny64_nt_r0 | 600 | 228.9 | 29 |
| skinny64_nt | long900/skinny64_nt_r1 | 600 | 300.0 | 23 |
| skinny64_nt | long/skinny64_nt_r0 | 180 | 72.9 | 7 |
| skinny64_nt | long/skinny64_nt_r1 | 180 | 72.9 | 34 |
| skinny64_nt | long/skinny64_nt_r2 | 180 | 90.0 | 16 |
| skinny64_nt | long/skinny64_nt_r3 | 180 | 82.6 | 13 |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p0 | 1500 | 526.3 | 28 |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p1 | 1500 | 364.5 | 12 |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p2 | 1500 | 569.4 | 43 |
| skinny64_nt | long1800/skinny64_nt_cold_bf5_p3 | 1500 | 750.0 | 14 |
| skinny64_nt | start/alone/skinny64_nt_b2b_bf5_p0 | 180 | 24.1 | 9 |
| skinny64_nt | start/alone/skinny64_nt_b2b_bf5_p1 | 180 | 60.9 | 15 |
| skinny64_nt | start/alone/skinny64_nt_b2b_bf5_p2 | 180 | 90.0 | 10 |
| skinny64_nt | start/alone/skinny64_nt_b2b_bf5_p3 | 180 | 90.0 | 12 |
| skinny64_nt | start/alone/skinny64_nt_cold_bf5_p0 | 180 | 90.0 | 15 |
| skinny64_nt | start/alone/skinny64_nt_cold_bf5_p1 | 180 | 62.9 | 10 |
| skinny64_nt | start/alone/skinny64_nt_cold_bf5_p2 | 180 | 62.9 | 13 |
| skinny64_nt | start/alone/skinny64_nt_cold_bf5_p3 | 180 | 90.0 | 31 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b15_p0 | 180 | 39.1 | 8 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b15_p1 | 180 | 77.6 | 23 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b15_p2 | 180 | 67.4 | 13 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b15_p3 | 180 | 90.0 | 12 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b75_p0 | 180 | 56.8 | 18 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b75_p1 | 180 | 74.0 | 18 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b75_p2 | 180 | 15.1 | 5 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b75_p3 | 180 | 20.9 | 10 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b95_p0 | 180 | 90.0 | 17 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b95_p1 | 180 | 51.3 | 8 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b95_p2 | 180 | 90.0 | 16 |
| skinny64_nt | start/busy/skinny64_nt_b2b_b95_p3 | 180 | 65.4 | 8 |
| skinny64_nt | start/busy/skinny64_nt_b2b_bf5_p0 | 180 | 50.5 | 16 |
| skinny64_nt | start/busy/skinny64_nt_b2b_bf5_p1 | 180 | 90.0 | 35 |
| skinny64_nt | start/busy/skinny64_nt_b2b_bf5_p2 | 180 | 63.3 | 10 |
| skinny64_nt | start/busy/skinny64_nt_b2b_bf5_p3 | 180 | 59.5 | 14 |
| skinny64_nt | start/busy/skinny64_nt_cold_b15_p0 | 180 | 10.1 | 10 |
| skinny64_nt | start/busy/skinny64_nt_cold_b15_p1 | 180 | 90.0 | 29 |
| skinny64_nt | start/busy/skinny64_nt_cold_b15_p2 | 180 | 55.0 | 16 |
| skinny64_nt | start/busy/skinny64_nt_cold_b15_p3 | 180 | 90.0 | 10 |
| skinny64_nt | start/busy/skinny64_nt_cold_b75_p0 | 180 | 32.1 | 8 |
| skinny64_nt | start/busy/skinny64_nt_cold_b75_p1 | 180 | 90.0 | 8 |
| skinny64_nt | start/busy/skinny64_nt_cold_b75_p2 | 180 | 78.8 | 21 |
| skinny64_nt | start/busy/skinny64_nt_cold_b75_p3 | 180 | 16.8 | 9 |
| skinny64_nt | start/busy/skinny64_nt_cold_b95_p0 | 180 | 75.8 | 7 |
| skinny64_nt | start/busy/skinny64_nt_cold_b95_p1 | 180 | 90.0 | 10 |
| skinny64_nt | start/busy/skinny64_nt_cold_b95_p2 | 180 | 78.2 | 15 |
| skinny64_nt | start/busy/skinny64_nt_cold_b95_p3 | 180 | 70.1 | 11 |
| skinny64_nt | start/busy/skinny64_nt_cold_bf5_p0 | 180 | 63.3 | 22 |
| skinny64_nt | start/busy/skinny64_nt_cold_bf5_p1 | 180 | 12.5 | 5 |
| skinny64_nt | start/busy/skinny64_nt_cold_bf5_p2 | 180 | 24.3 | 17 |
| skinny64_nt | start/busy/skinny64_nt_cold_bf5_p3 | 180 | 90.0 | 12 |
| read1g | repeat/read1g_p0_r0 | 600 | 134.7 | 6 |
| read1g | repeat/read1g_p0_r1 | 600 | 252.3 | 4 |
| read1g | repeat/read1g_p0_r2 | 600 | 21.2 | 3 |
| read1g | repeat/read1g_p0_r3 | 600 | 300.0 | 4 |
| read1g | repeat/read1g_p0_r4 | 600 | 10.0 | 4 |
| read1g | long/read1g_r0 | 180 | 9.9 | 9 |
| read1g | long/read1g_r1 | 180 | 10.0 | 9 |
| read1g | long/read1g_r2 | 180 | 5.0 | 9 |
| read1g | long/read1g_r3 | 180 | 9.9 | 9 |
| read1g | long1800/read1g_cold_bf5_p0 | 1500 | 600.1 | 24 |
| read1g | long1800/read1g_cold_bf5_p1 | 1500 | 702.4 | 22 |
| read64 | repeat/read64_p0_r0 | 600 | 300.0 | 16 |
| read64 | repeat/read64_p0_r1 | 600 | 180.4 | 20 |
| read64 | repeat/read64_p0_r2 | 600 | 266.3 | 11 |
| read64 | repeat/read64_p0_r3 | 600 | 212.2 | 13 |
| read64 | repeat/read64_p0_r4 | 600 | 293.6 | 22 |
| read64 | long900/read64_r0 | 600 | 82.8 | 10 |
| read64 | long900/read64_r1 | 600 | 190.4 | 13 |
| read64 | long/read64_r0 | 180 | 90.0 | 17 |
| read64 | long/read64_r1 | 180 | 42.2 | 11 |
| read64 | long/read64_r2 | 180 | 90.0 | 40 |
| read64 | long/read64_r3 | 180 | 90.0 | 30 |
| read64 | long1800/read64_cold_bf5_p0 | 1500 | 319.7 | 5 |
| read64 | long1800/read64_cold_bf5_p1 | 1500 | 157.5 | 11 |
| read64 | long1800/read64_cold_bf5_p2 | 1500 | 276.8 | 17 |
| read64 | long1800/read64_cold_bf5_p3 | 1500 | 255.8 | 16 |
| read64 | start/alone/read64_b2b_bf5_p0 | 180 | 56.4 | 16 |
| read64 | start/alone/read64_b2b_bf5_p1 | 180 | 24.5 | 17 |
| read64 | start/alone/read64_b2b_bf5_p2 | 180 | 30.0 | 8 |
| read64 | start/alone/read64_b2b_bf5_p3 | 180 | 50.5 | 25 |
| read64 | start/alone/read64_cold_bf5_p0 | 180 | 13.4 | 6 |
| read64 | start/alone/read64_cold_bf5_p1 | 180 | 59.5 | 19 |
| read64 | start/alone/read64_cold_bf5_p2 | 180 | 33.4 | 16 |
| read64 | start/alone/read64_cold_bf5_p3 | 180 | 90.0 | 27 |
| read64 | start/busy/read64_b2b_b15_p0 | 180 | 90.0 | 33 |
| read64 | start/busy/read64_b2b_b15_p1 | 180 | 56.8 | 8 |
| read64 | start/busy/read64_b2b_b15_p2 | 180 | 57.7 | 17 |
| read64 | start/busy/read64_b2b_b15_p3 | 180 | 52.1 | 28 |
| read64 | start/busy/read64_b2b_b75_p0 | 180 | 39.1 | 7 |
| read64 | start/busy/read64_b2b_b75_p1 | 180 | 63.8 | 11 |
| read64 | start/busy/read64_b2b_b75_p2 | 180 | 50.1 | 20 |
| read64 | start/busy/read64_b2b_b75_p3 | 180 | 51.3 | 20 |
| read64 | start/busy/read64_b2b_b95_p0 | 180 | 60.0 | 8 |
| read64 | start/busy/read64_b2b_b95_p1 | 180 | 71.2 | 9 |
| read64 | start/busy/read64_b2b_b95_p2 | 180 | 87.2 | 30 |
| read64 | start/busy/read64_b2b_b95_p3 | 180 | 65.4 | 11 |
| read64 | start/busy/read64_b2b_bf5_p0 | 180 | 90.0 | 16 |
| read64 | start/busy/read64_b2b_bf5_p1 | 180 | 59.5 | 15 |
| read64 | start/busy/read64_b2b_bf5_p2 | 180 | 90.0 | 27 |
| read64 | start/busy/read64_b2b_bf5_p3 | 180 | 43.2 | 7 |
| read64 | start/busy/read64_cold_b15_p0 | 180 | 53.4 | 10 |
| read64 | start/busy/read64_cold_b15_p1 | 180 | 63.3 | 11 |
| read64 | start/busy/read64_cold_b15_p2 | 180 | 90.0 | 22 |
| read64 | start/busy/read64_cold_b15_p3 | 180 | 75.8 | 27 |
| read64 | start/busy/read64_cold_b75_p0 | 180 | 89.3 | 18 |
| read64 | start/busy/read64_cold_b75_p1 | 180 | 62.4 | 9 |
| read64 | start/busy/read64_cold_b75_p2 | 180 | 46.4 | 25 |
| read64 | start/busy/read64_cold_b75_p3 | 180 | 50.5 | 12 |
| read64 | start/busy/read64_cold_b95_p0 | 180 | 90.0 | 10 |
| read64 | start/busy/read64_cold_b95_p1 | 180 | 79.4 | 22 |
| read64 | start/busy/read64_cold_b95_p2 | 180 | 25.0 | 16 |
| read64 | start/busy/read64_cold_b95_p3 | 180 | 90.0 | 15 |
| read64 | start/busy/read64_cold_bf5_p0 | 180 | 65.9 | 14 |
| read64 | start/busy/read64_cold_bf5_p1 | 180 | 90.0 | 11 |
| read64 | start/busy/read64_cold_bf5_p2 | 180 | 62.4 | 8 |
| read64 | start/busy/read64_cold_bf5_p3 | 180 | 43.9 | 32 |

## Stage 2: the parts of one cold run (SD over the steady part, %)

| kernel | 1 s means | warm-up | wobble | slow | fast |
|---|---|---|---|---|---|
| gemm_pb | 0.099 | 0.000 | 0.063 | 0.011 | 0.072 |
| read64 | 0.289 | 0.001 | 0.179 | 0.150 | 0.123 |
| skinny64_nt | 0.129 | 0.000 | 0.076 | 0.061 | 0.078 |

## Stage 2: Allan deviation floor

| kernel | run | floor % | at tau s |
|---|---|---|---|
| gemm_pb | repeat/gemm_pb_p0_r2 | 0.010 | 99.5 |
| gemm_lp | long/gemm_lp_r1 | 0.012 | 31.7 |
| gemm_short | repeat/gemm_short_p0_r0 | 0.010 | 99.5 |
| skinny64 | long/skinny64_r3 | 0.031 | 7.9 |
| gemm_short_pb | repeat/gemm_short_pb_p0_r4 | 0.007 | 99.5 |
| skinny64_nt | repeat/skinny64_nt_p0_r3 | 0.052 | 12.8 |
| read1g | repeat/read1g_p0_r1 | 0.013 | 150.0 |
| read64 | repeat/read64_p0_r4 | 0.106 | 150.0 |

## Stage 2: discard for a bias below a tolerance (33 s windows, all cold runs)

| kernel | cold runs | 1% | 0.5% | 0.25% | 0.1% |
|---|---|---|---|---|---|
| gemm_pb | 31 | 10 s | 40 s | 90 s | 660 s |
| gemm_lp | 24 | 0 s | 0 s | 0 s | 20 s |
| gemm_short | 29 | 0 s | 0 s | 0 s | 80 s |
| skinny64 | 24 | 0 s | 0 s | 100 s | 180 s |
| gemm_short_pb | 31 | 0 s | 10 s | 60 s | 800 s |
| skinny64_nt | 35 | 0 s | 890 s | 1400 s | 1670 s |
| read1g | 31 | 0 s | 180 s | 710 s | 1430 s |
| read64 | 35 | 130 s | 1610 s | 1680 s | never |

## Stage 3: variance components (SD %, 95% interval)

| kernel | block s | block | allocation | process | unit | crossover s | naive 'differ' % | unit 'differ' % |
|---|---|---|---|---|---|---|---|---|
| gemm_pb | 10 | 0.081 (0.067 to 0.101) | 0.177 (0.126 to 0.244) | 0.017 (0.000 to 0.155) | process | 1 | 85 | 0 |
| gemm_short | 10 | 0.036 (0.030 to 0.045) | 0.615 (0.458 to 0.830) | 0.000 (0.000 to 0.417) | process | 1 | 96 | 0 |
| read64 | 10 | 0.207 (0.172 to 0.258) | 0.000 (0.000 to 0.130) | 0.197 (0.108 to 0.503) | process | 52 | 96 | 0 |
| skinny64_nt | 10 | 0.112 (0.093 to 0.140) | 0.260 (0.187 to 0.358) | 0.149 (0.041 to 0.430) | process | 1 | 91 | 13 |

- gemm_pb: process SD upper bound 0.155% >= half the allocation SD (0.177% / 2): the unit is a process
- gemm_short: process SD upper bound 0.417% >= half the allocation SD (0.615% / 2): the unit is a process
- read64: process SD upper bound 0.503% >= half the allocation SD (0.000% / 2): the unit is a process
- skinny64_nt: process SD upper bound 0.430% >= half the allocation SD (0.260% / 2): the unit is a process
