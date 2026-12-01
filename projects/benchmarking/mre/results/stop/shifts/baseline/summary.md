# Level shifts

Directories: long900, long, consistency. 94 runs of at least 180 s. Node logs: node8.log.

A shift: a local peak of the difference between the 60 s means after and before a second, at least 0.2% and 4 SE (positive: slower after). Sharpness: the 20 s difference / the 60 s one (step about 1, ramp about 1/3). Channels: the 30 s after minus 30 s before change, in robust SDs of that channel's 30 s change over the run; listed if at least 3.

| run | bus | t s | size % | z | sharpness | duration s | channels that moved (change, z) | node |
|---|---|---|---|---|---|---|---|---|
| long900/gemm_pb_r1 | f5 | 60 | +0.37 | 4.2 | 0.40 ramp | 840 (end) | xcd_w -2.83 (-6.3), clk_mhz[1] -3.04 (-4.1), ppt_frac -0.0002 (-4.0), XCD mJ per dispatch -0.346 (-3.7), clk_mhz max -2.42 (-3.7), socket_power_smoothed_w -0.117 (-3.1) | no log |
| long900/read64_r0 | f5 | 61 | +0.52 | 8.7 | 0.60 step | 83 | none | no log |
| long900/read64_r0 | f5 | 144 | -0.31 | 5.1 | 0.83 step | 61 | none | no log |
| long900/read64_r0 | f5 | 205 | +0.26 | 4.4 | 0.30 ramp | 137 | none | no log |
| long900/read64_r0 | f5 | 342 | +0.26 | 4.3 | 1.15 step | 558 (end) | none | no log |
| long900/read64_r1 | f5 | 292 | +0.53 | 6.2 | 1.12 step | 167 | busy_min -0.0325 (-4.7), socket_w -5.94 (-3.9), socket_power_smoothed_w -5.92 (-3.9), aid_w -0.711 (-3.5), dram_gbps -29.3 (-3.1), hbm_w -0.775 (-3.0) | no log |
| long900/read64_r1 | f5 | 459 | +0.39 | 4.5 | 0.39 ramp | 441 (end) | none | no log |
| long900/skinny64_nt_r0 | f5 | 76 | +0.24 | 10.8 | 0.92 step | 393 | dram_gbps -14.1 (-4.7), hbm_w -0.478 (-4.7), aid_w -0.415 (-3.9), XCD mJ per dispatch +0.326 (+3.9), clk_mhz[4] +4.34 (+3.7), clk_mhz max +3.74 (+3.7) | no log |
| long900/skinny64_nt_r0 | f5 | 469 | +0.24 | 10.8 | 0.85 step | 251 | dram_gbps -12.4 (-4.1), XCD mJ per dispatch +0.336 (+4.0), clk_mhz[3] +4.27 (+3.3), clk_mhz max +3.22 (+3.2), clk_mhz[5] +4.05 (+3.2), hbm_w -0.325 (-3.1) | no log |
| long900/skinny64_nt_r0 | f5 | 720 | +0.20 | 9.2 | 1.01 step | 120 | dram_gbps -11.1 (-3.7), HBM mJ per dispatch +0.06 (+3.5) | no log |
| long900/skinny64_nt_r0 | f5 | 840 | -0.21 | 9.3 | -0.03 ramp | 60 (end) | busy_min -0.0143 (-5.6), hbm_c[1] -0.616 (-3.6), hbm_c[0] -0.616 (-3.6), hbm_c max -0.616 (-3.6) | no log |
| long900/skinny64_nt_r1 | f5 | 234 | +0.70 | 24.5 | 0.90 step | 61 | dram_gbps -39.4 (-7.4), hbm_w -1.06 (-7.4), HBM mJ per dispatch +0.152 (+5.6), aid_w -0.943 (-5.4), socket mJ per dispatch +1.31 (+5.3), XCD mJ per dispatch +0.756 (+5.1) | no log |
| long900/skinny64_nt_r1 | f5 | 295 | +0.21 | 7.3 | 0.49 ramp | 172 | clk_mhz[5] +5.91 (+3.1) | no log |
| long900/skinny64_nt_r1 | f5 | 467 | +0.44 | 15.4 | 0.99 step | 87 | hbm_w -0.768 (-5.3), dram_gbps -28.1 (-5.3), socket mJ per dispatch +1.03 (+4.1), clk_mhz[2] +6.15 (+4.1), HBM mJ per dispatch +0.109 (+4.0), XCD mJ per dispatch +0.589 (+4.0) | no log |
| long900/skinny64_nt_r1 | f5 | 554 | -1.00 | 35.1 | 1.06 step | 286 | dram_gbps +65.6 (+12.4), hbm_w +1.68 (+11.9), HBM mJ per dispatch -0.271 (-10.3), clk_mhz[2] -14.5 (-10.0), socket mJ per dispatch -2.38 (-9.9), XCD mJ per dispatch -1.33 (-9.4) | no log |
| long900/skinny64_nt_r1 | f5 | 840 | +0.30 | 10.4 | 0.36 ramp | 60 (end) | none | no log |
| long/gemm_pb_r0 | f5 | 60 | +0.27 | 6.1 | 0.18 ramp | 240 (end) | hbm_c[3] +0.458 (+4.8), hbm_c[2] +0.457 (+4.7), hbm_c min +0.457 (+4.7), aid_c[2] +0.326 (+4.5), aid_c min +0.391 (+4.2), socket_c +0.371 (+4.0) | no log |
| long/gemm_pb_r1 | f5 | 60 | +0.31 | 4.6 | 0.10 ramp | 240 (end) | hbm_c min +0.713 (+5.6), hbm_c[3] +0.714 (+5.6), hbm_c[2] +0.713 (+5.6), aid_c[1] +0.294 (+4.0), clk_mhz min -2.06 (-3.4), socket mJ per dispatch +0.339 (+3.4) | no log |
| long/gemm_pb_r2 | f5 | 60 | +0.34 | 5.0 | -0.12 ramp | 240 (end) | hbm_max_c +0.879 (+13.5), hbm_c[3] +0.716 (+8.6), hbm_c[2] +0.716 (+8.5), hbm_c min +0.715 (+8.5), xcd_w -3.26 (-6.1), clk_mhz max -2.97 (-4.3) | no log |
| long/gemm_pb_r3 | e5 | 60 | +0.33 | 7.1 | 0.45 ramp | 240 (end) | xcd_w -3.89 (-3.4), clk_mhz min -2.07 (-3.2) | no log |
| long/read64_r1 | f5 | 132 | +0.34 | 6.0 | 0.81 step | 168 (end) | none | no log |
| long/read64_r2 | f5 | 117 | -0.28 | 4.5 | 0.59 step | 183 (end) | none | no log |
| long/read64_r3 | e5 | 89 | +0.40 | 4.4 | 0.41 ramp | 117 | hbm_max_c +0.575 (+13.3), xcd_c[0] +0.415 (+11.7), xcd_c max +0.415 (+11.7) | no log |
| long/read64_r3 | e5 | 206 | -0.36 | 4.0 | 0.83 step | 94 (end) | none | no log |
| long/skinny64_nt_r1 | f5 | 61 | -0.38 | 15.0 | 0.69 step | 179 | HBM mJ per dispatch -0.165 (-6.3), hbm_max_c +0.808 (+5.9), socket mJ per dispatch -0.417 (-3.8), clk_mhz[0] -6.22 (-3.6), aid_c min +0.262 (+3.1) | no log |
| long/skinny64_nt_r1 | f5 | 240 | +0.40 | 15.6 | 0.00 ramp | 60 (end) | none | no log |
| long/skinny64_nt_r3 | e5 | 124 | -0.33 | 11.5 | 1.32 step | 176 (end) | dram_gbps +23.2 (+9.2), HBM mJ per dispatch -0.1 (-5.9), hbm_w +0.576 (+4.4), clk_mhz min -5.12 (-4.0), ppt_frac +0.0293 (+4.0), clk_mhz[4] -3.62 (-3.9) | no log |
| consistency/gemm_pb_b95_p0 | 95 | 60 | +0.27 | 5.7 | 0.15 ramp | 240 (end) | xcd_c[1] -0.215 (-3.0), xcd_c min -0.215 (-3.0) | no log |
| consistency/gemm_short_pb_b75_p3 | 75 | 204 | +0.26 | 9.7 | 0.37 ramp | 96 (end) | none | no log |
| consistency/skinny64_b15_p0 | 15 | 60 | -0.20 | 21.2 | 0.93 step | 120 (end) | dram_gbps +10.7 (+3.9), hbm_w +0.413 (+3.2) | no log |
| consistency/skinny64_nt_b95_p1 | 95 | 120 | +0.30 | 10.6 | 0.79 step | 60 (end) | none | no log |
| consistency/skinny64_nt_b95_p3 | 95 | 102 | +0.29 | 8.3 | 1.37 step | 78 (end) | aid_w -0.647 (-3.8), clk_mhz[1] +3.23 (+3.7), dram_gbps -23.7 (-3.7), clk_mhz min +3.09 (+3.7), clk_mhz[3] +3.8 (+3.6), ppt0_limit_mhz +1.52 (+3.6) | no log |

## Runs without a shift

long900/gemm_pb_r0 (SE 0.080%), long900/gemm_short_pb_r0 (SE 0.026%), long900/gemm_short_pb_r1 (SE 0.020%), long/gemm_lp_r0 (SE 0.054%), long/gemm_lp_r1 (SE 0.052%), long/gemm_lp_r2 (SE 0.074%), long/gemm_lp_r3 (SE 0.067%), long/gemm_short_pb_r0 (SE 0.038%), long/gemm_short_pb_r1 (SE 0.010%), long/gemm_short_pb_r2 (SE 0.033%), long/gemm_short_pb_r3 (SE 0.015%), long/gemm_short_r0 (SE 0.022%), long/gemm_short_r1 (SE 0.032%), long/gemm_short_r2 (SE 0.020%), long/gemm_short_r3 (SE 0.023%), long/read1g_r0 (SE 0.009%), long/read1g_r1 (SE 0.010%), long/read1g_r2 (SE 0.009%), long/read1g_r3 (SE 0.009%), long/read64_r0 (SE 0.042%), long/skinny64_nt_r0 (SE 0.025%), long/skinny64_nt_r2 (SE 0.025%), long/skinny64_r0 (SE 0.023%), long/skinny64_r1 (SE 0.023%), long/skinny64_r2 (SE 0.020%), long/skinny64_r3 (SE 0.018%), consistency/gemm_pb_b15_p0 (SE 0.021%), consistency/gemm_pb_b15_p1 (SE 0.028%), consistency/gemm_pb_b15_p2 (SE 0.017%), consistency/gemm_pb_b15_p3 (SE 0.042%), consistency/gemm_pb_b75_p0 (SE 0.070%), consistency/gemm_pb_b75_p1 (SE 0.052%), consistency/gemm_pb_b75_p2 (SE 0.062%), consistency/gemm_pb_b75_p3 (SE 0.065%), consistency/gemm_pb_b95_p1 (SE 0.055%), consistency/gemm_pb_b95_p2 (SE 0.037%), consistency/gemm_pb_b95_p3 (SE 0.073%), consistency/gemm_pb_bf5_p0 (SE 0.068%), consistency/gemm_pb_bf5_p1 (SE 0.066%), consistency/gemm_pb_bf5_p2 (SE 0.091%), consistency/gemm_pb_bf5_p3 (SE 0.082%), consistency/gemm_short_pb_b15_p0 (SE 0.012%), consistency/gemm_short_pb_b15_p1 (SE 0.012%), consistency/gemm_short_pb_b15_p2 (SE 0.019%), consistency/gemm_short_pb_b15_p3 (SE 0.024%), consistency/gemm_short_pb_b75_p0 (SE 0.015%), consistency/gemm_short_pb_b75_p1 (SE 0.020%), consistency/gemm_short_pb_b75_p2 (SE 0.018%), consistency/gemm_short_pb_b95_p0 (SE 0.018%), consistency/gemm_short_pb_b95_p1 (SE 0.009%), consistency/gemm_short_pb_b95_p2 (SE 0.008%), consistency/gemm_short_pb_b95_p3 (SE 0.014%), consistency/gemm_short_pb_bf5_p0 (SE 0.015%), consistency/gemm_short_pb_bf5_p1 (SE 0.013%), consistency/gemm_short_pb_bf5_p2 (SE 0.011%), consistency/gemm_short_pb_bf5_p3 (SE 0.017%), consistency/skinny64_b15_p1 (SE 0.015%), consistency/skinny64_b15_p3 (SE 0.027%), consistency/skinny64_b75_p0 (SE 0.019%), consistency/skinny64_b75_p1 (SE 0.024%), consistency/skinny64_b75_p2 (SE 0.027%), consistency/skinny64_b75_p3 (SE 0.030%), consistency/skinny64_b95_p1 (SE 0.023%), consistency/skinny64_b95_p2 (SE 0.021%), consistency/skinny64_b95_p3 (SE 0.024%), consistency/skinny64_bf5_p0 (SE 0.021%), consistency/skinny64_bf5_p1 (SE 0.017%), consistency/skinny64_bf5_p2 (SE 0.026%), consistency/skinny64_nt_b15_p0 (SE 0.041%), consistency/skinny64_nt_b75_p0 (SE 0.031%), consistency/skinny64_nt_b75_p2 (SE 0.030%), consistency/skinny64_nt_b75_p3 (SE 0.017%), consistency/skinny64_nt_b95_p2 (SE 0.047%), consistency/skinny64_nt_bf5_p0 (SE 0.038%), consistency/skinny64_nt_bf5_p1 (SE 0.025%)

## How often each channel moved with a step

Over the shifts of kind step: how many had |z| >= 3 in that channel, and the median z (signed by the direction of the time shift, so a channel that always rises when time rises has a positive median).

| channel | steps with abs z >= 3 | median signed z |
|---|---|---|
| dram_gbps | 10 / 18 | -3.4 |
| hbm_w | 8 / 18 | -2.4 |
| clk_mhz max | 7 / 18 | +1.7 |
| clk_mhz[0] | 7 / 18 | +1.5 |
| clk_mhz[4] | 7 / 18 | +1.4 |
| HBM mJ per dispatch | 6 / 18 | +2.5 |
| aid_w | 6 / 18 | -2.1 |
| clk_mhz min | 6 / 18 | +1.6 |
| clk_mhz[1] | 6 / 18 | +2.1 |
| clk_mhz[3] | 6 / 18 | +1.9 |
| socket mJ per dispatch | 6 / 18 | +2.2 |
| XCD mJ per dispatch | 5 / 18 | +2.7 |
| clk_mhz[2] | 5 / 18 | +1.5 |
| clk_mhz[5] | 5 / 18 | +1.6 |
| ppt0_limit_mhz | 5 / 18 | +0.9 |
| clk_mhz[7] | 4 / 18 | +1.1 |
| clk_mhz[6] | 3 / 18 | +1.1 |
| ppt_frac | 3 / 18 | -0.2 |
| socket_power_smoothed_w | 2 / 18 | -1.8 |
| socket_w | 2 / 18 | -1.8 |
| aid_c min | 1 / 18 | -0.1 |
| busy_min | 1 / 18 | -0.3 |
| hbm_c max | 1 / 18 | -0.2 |
| hbm_c min | 1 / 18 | -0.1 |
| hbm_c[0] | 1 / 18 | -0.2 |
| hbm_c[1] | 1 / 18 | -0.2 |
| hbm_c[2] | 1 / 18 | -0.1 |
| hbm_c[3] | 1 / 18 | -0.1 |
| hbm_max_c | 1 / 18 | -0.3 |
| xcd_w | 1 / 18 | -0.5 |
| DRAM MB per dispatch | 0 / 18 | -0.9 |
| aid_c max | 0 / 18 | +0.1 |
| aid_c[0] | 0 / 18 | -0.1 |
| aid_c[1] | 0 / 18 | +0.1 |
| aid_c[2] | 0 / 18 | +0.1 |
| aid_c[3] | 0 / 18 | +0.0 |
| socket_c | 0 / 18 | +0.1 |
| xcd_c max | 0 / 18 | +0.0 |
| xcd_c min | 0 / 18 | +0.0 |
| xcd_c[0] | 0 / 18 | +0.0 |
| xcd_c[1] | 0 / 18 | +0.0 |
