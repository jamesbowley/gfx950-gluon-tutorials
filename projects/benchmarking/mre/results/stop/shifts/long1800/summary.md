# Level shifts

Directories: long1800. 10 runs of at least 180 s. Node logs: node10.log, node11.log, node12.log, node8.log, node9.log.

A shift: a local peak of the difference between the 60 s means after and before a second, at least 0.2% and 4 SE (positive: slower after). Sharpness: the 20 s difference / the 60 s one (step about 1, ramp about 1/3). Channels: the 30 s after minus 30 s before change, in robust SDs of that channel's 30 s change over the run; listed if at least 3.

| run | bus | t s | size % | z | sharpness | duration s | channels that moved (change, z) | node |
|---|---|---|---|---|---|---|---|---|
| long1800/read1g_cold_bf5_p0 | f5 | 1446 | -0.22 | 28.3 | 0.94 step | 354 (end) | dram_gbps +12.7 (+12.2), hbm_w +0.391 (+7.8), aid_w +0.301 (+5.5), HBM mJ per dispatch -0.0377 (-4.3) | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 102 | +0.48 | 7.1 | 1.23 step | 896 | aid_w -0.956 (-5.4), hbm_w -0.952 (-4.9), socket_power_smoothed_w -6.14 (-4.6), xcd_w -1.23 (-4.6), socket_w -6.11 (-4.6), dram_gbps -37 (-4.2) | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 998 | -0.32 | 4.8 | 0.77 step | 85 | DRAM MB per dispatch +0.000346 (+3.0) | -24 s: amd-smi GPU 0 (0000:05:00.0) power 293 -> 1265 W |
| long1800/read64_cold_bf5_p0 | f5 | 1083 | +0.33 | 4.8 | 0.61 step | 153 | none | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 1236 | -0.40 | 6.0 | 0.83 step | 62 | hbm_c max +0.249 (+6.1), hbm_c[0] +0.249 (+6.1), hbm_c[1] +0.248 (+6.1) | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 1298 | +0.36 | 5.3 | 0.91 step | 298 | none | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 1596 | -0.44 | 6.5 | 1.22 step | 62 | aid_w +0.838 (+4.7), socket mJ per dispatch -0.0523 (-4.5), hbm_w +0.825 (+4.2), xcd_w +1.08 (+4.1), dram_gbps +33.6 (+3.8), hbm_max_c +0.0682 (+3.7) | nothing |
| long1800/read64_cold_bf5_p0 | f5 | 1658 | +0.32 | 4.7 | 0.64 step | 142 (end) | none | -16 s: process 3658455 N/A (1.2 GB) appeared on amd-smi GPU 0 (0000:05:00.0); -16 s: process 3640381 N/A left amd-smi GPU 0 (0000:05:00.0); -16 s: load average 5.68 -> 7.00; -16 s: amd-smi GPU 0 (0000:05:00.0) power 1377 -> 686 W; -6 s: amd-smi GPU 0 (0000:05:00.0) power 686 -> 1400 W |
| long1800/read64_cold_bf5_p1 | f5 | 60 | +0.42 | 7.2 | -0.34 ramp | 154 | hbm_c min +0.29 (+9.0), hbm_c[3] +0.289 (+8.9), hbm_c[2] +0.288 (+8.9), hbm_c max +0.381 (+6.9), hbm_c[1] +0.38 (+6.8), hbm_c[0] +0.379 (+6.7) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 214 | +0.29 | 5.0 | 0.80 step | 486 | hbm_max_c +0.277 (+4.1) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 700 | +0.31 | 5.3 | 1.00 step | 114 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 814 | -0.26 | 4.5 | 0.10 ramp | 62 | aid_c[2] -0.249 (-3.1) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 876 | +0.29 | 4.9 | 1.48 step | 71 | hbm_max_c -0.403 (-6.1), xcd_c max -0.446 (-3.2), xcd_c[0] -0.446 (-3.2), hbm_c min -0.0968 (-3.1), hbm_c[2] -0.0958 (-3.0), hbm_c[3] -0.0956 (-3.0) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 947 | -0.65 | 11.2 | 0.99 step | 69 | hbm_max_c +0.438 (+6.6), aid_w +1.04 (+4.7), xcd_w +1.51 (+4.6), hbm_w +1.09 (+4.5), dram_gbps +47.3 (+4.4), HBM mJ per dispatch -0.0134 (-4.3) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1016 | +0.48 | 8.2 | 0.21 ramp | 121 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1137 | -0.29 | 5.0 | 0.33 ramp | 110 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1247 | -0.34 | 5.8 | 1.46 step | 86 | hbm_c min +0.177 (+5.4), hbm_c[2] +0.175 (+5.4), hbm_c[3] +0.175 (+5.3), hbm_w +1.01 (+4.2) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1333 | +0.36 | 6.3 | 0.32 ramp | 89 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1422 | -0.43 | 7.4 | 0.40 ramp | 132 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1554 | +0.28 | 4.8 | 1.74 step | 61 | none | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1615 | -0.32 | 5.5 | 0.28 ramp | 101 | DRAM MB per dispatch -0.000372 (-4.1), busy_min -0.000503 (-3.0) | nothing |
| long1800/read64_cold_bf5_p1 | f5 | 1716 | -0.27 | 4.7 | 1.49 step | 84 (end) | none | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 60 | +0.35 | 5.5 | -0.11 ramp | 387 | hbm_max_c +0.464 (+17.4), hbm_c max +0.396 (+11.8), hbm_c[1] +0.393 (+11.7), hbm_c[0] +0.392 (+11.7), clk_mhz min -3.91 (-3.8), clk_mhz[3] -3.92 (-3.8) | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 447 | -0.53 | 8.3 | 0.75 step | 93 | hbm_c[2] +0.384 (+6.8), hbm_c[3] +0.384 (+6.7), hbm_c min +0.383 (+6.7), hbm_max_c +0.101 (+3.7), hbm_w +0.672 (+3.3), xcd_w +0.867 (+3.1) | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 540 | +0.55 | 8.6 | 1.23 step | 371 | hbm_max_c -0.121 (-4.6), dram_gbps -36.7 (-4.4), hbm_w -0.852 (-4.2), aid_w -0.846 (-4.1), HBM mJ per dispatch +0.0104 (+4.1), xcd_w -1.06 (-3.9) | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 911 | -0.34 | 5.3 | 0.83 step | 187 | none | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 1098 | +0.40 | 6.2 | 0.63 step | 467 | xcd_c[0] +0.293 (+3.8), xcd_c max +0.293 (+3.8) | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 1565 | -0.62 | 9.7 | 0.47 ramp | 64 | hbm_c max +0.276 (+8.2), hbm_c[1] +0.274 (+8.2), hbm_c[0] +0.275 (+8.1), xcd_c[1] +0.369 (+7.5), xcd_c min +0.369 (+7.5), hbm_c[2] +0.309 (+5.4) | nothing |
| long1800/read64_cold_bf5_p2 | f5 | 1629 | +0.64 | 9.9 | 0.87 step | 171 (end) | hbm_max_c -0.118 (-4.5), dram_gbps -32.9 (-3.9), hbm_w -0.781 (-3.8), socket_power_smoothed_w -5.76 (-3.8), socket_w -5.78 (-3.7), aid_w -0.743 (-3.6) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 60 | +0.59 | 11.7 | 0.44 ramp | 146 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 206 | -0.46 | 9.0 | 0.41 ramp | 66 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 272 | +0.52 | 10.3 | 0.63 step | 87 | ppt_frac -0.0001 (-4.0), hbm_max_c -0.0325 (-3.8), hbm_c[2] -0.337 (-3.4), hbm_c[3] -0.337 (-3.4), hbm_c min -0.337 (-3.4), socket mJ per dispatch +0.048 (+3.3) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 359 | -0.33 | 6.6 | 0.74 step | 373 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 732 | -0.34 | 6.7 | 0.79 step | 107 | xcd_c[0] +0.141 (+3.2), xcd_c max +0.141 (+3.2) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 839 | +0.33 | 6.6 | 0.85 step | 131 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 970 | -0.24 | 4.7 | 0.93 step | 126 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 1096 | +0.31 | 6.1 | 1.34 step | 195 | xcd_c[0] -0.172 (-4.0), xcd_c max -0.172 (-4.0) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 1291 | +0.26 | 5.1 | 0.21 ramp | 159 | none | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 1450 | -0.38 | 7.5 | 0.46 ramp | 97 | clk_mhz[1] -1.96 (-3.1) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 1547 | +0.46 | 9.0 | 0.96 step | 155 | xcd_c[0] -0.3 (-6.9), xcd_c max -0.3 (-6.9) | nothing |
| long1800/read64_cold_bf5_p3 | f5 | 1702 | -0.48 | 9.4 | 1.01 step | 98 (end) | hbm_max_c +0.128 (+14.6), hbm_c[0] +0.232 (+6.0), hbm_c max +0.233 (+6.0), hbm_c[1] +0.231 (+6.0), aid_c min +0.227 (+4.3), hbm_c[2] +0.421 (+4.1) | nothing |
| long1800/skinny64_nt_cold_bf5_p0 | f5 | 291 | -0.44 | 17.2 | 0.84 step | 173 | dram_gbps +26.1 (+6.3), hbm_w +0.662 (+5.7), socket mJ per dispatch -1.05 (-5.4), HBM mJ per dispatch -0.108 (-5.2), clk_mhz[0] -6.16 (-4.7), aid_w +0.557 (+4.7) | nothing |
| long1800/skinny64_nt_cold_bf5_p0 | f5 | 464 | -0.36 | 14.1 | 0.88 step | 78 | busy_min +0.00482 (+10.1), dram_gbps +20.4 (+5.0), hbm_w +0.511 (+4.4), aid_w +0.509 (+4.3), HBM mJ per dispatch -0.0845 (-4.1), socket_w +1.77 (+3.7) | -8 s: process 3709708 N/A (1.2 GB) appeared on amd-smi GPU 0 (0000:05:00.0); -8 s: process 3692162 N/A left amd-smi GPU 0 (0000:05:00.0); -8 s: amd-smi GPU 0 (0000:05:00.0) power 1373 -> 958 W; +3 s: amd-smi GPU 0 (0000:05:00.0) power 958 -> 1400 W |
| long1800/skinny64_nt_cold_bf5_p0 | f5 | 542 | -0.23 | 8.8 | 0.92 step | 159 | dram_gbps +13.2 (+3.2) | nothing |
| long1800/skinny64_nt_cold_bf5_p0 | f5 | 701 | +0.40 | 15.6 | 0.95 step | 531 | busy_min +0.00548 (+11.5), dram_gbps -23.7 (-5.6), clk_mhz[4] +7.1 (+5.1), HBM mJ per dispatch +0.103 (+5.0), hbm_w -0.571 (-4.8), aid_w -0.589 (-4.7) | -15 s: process 3726809 N/A (5.6 GB) appeared on amd-smi GPU 0 (0000:05:00.0); -15 s: process 3709708 N/A left amd-smi GPU 0 (0000:05:00.0); -15 s: amd-smi GPU 0 (0000:05:00.0) power 1400 -> 1259 W |
| long1800/skinny64_nt_cold_bf5_p0 | f5 | 1232 | +0.27 | 10.4 | 1.45 step | 568 (end) | dram_gbps -20.7 (-4.9), hbm_w -0.553 (-4.6), socket mJ per dispatch +0.824 (+4.2), clk_mhz[4] +5.75 (+4.1), clk_mhz min +7.7 (+4.1), XCD mJ per dispatch +0.514 (+4.0) | nothing |
| long1800/skinny64_nt_cold_bf5_p1 | f5 | 1140 | -0.40 | 18.4 | 0.87 step | 273 | dram_gbps +22.8 (+8.8), hbm_w +0.613 (+7.9), aid_w +0.528 (+7.1), socket mJ per dispatch -0.838 (-7.0), HBM mJ per dispatch -0.0881 (-7.0), ppt0_limit_mhz -1.65 (-5.6) | nothing |
| long1800/skinny64_nt_cold_bf5_p1 | f5 | 1413 | -0.30 | 13.7 | 0.82 step | 387 (end) | dram_gbps +16.6 (+6.4), hbm_w +0.427 (+5.5), HBM mJ per dispatch -0.0672 (-5.3), aid_w +0.385 (+5.2), socket mJ per dispatch -0.589 (-4.9) | nothing |
| long1800/skinny64_nt_cold_bf5_p2 | f5 | 651 | -0.24 | 10.4 | 0.83 step | 280 | hbm_max_c +0.107 (+5.1), dram_gbps +13.5 (+4.6), aid_w +0.39 (+4.3), hbm_w +0.375 (+3.9), HBM mJ per dispatch -0.0514 (-3.5) | nothing |
| long1800/skinny64_nt_cold_bf5_p2 | f5 | 931 | +0.21 | 9.2 | 1.16 step | 367 | dram_gbps -15.9 (-5.5), HBM mJ per dispatch +0.0686 (+5.1), hbm_c[0] -0.307 (-4.0), hbm_c[1] -0.306 (-4.0), hbm_c max -0.308 (-4.0), hbm_w -0.387 (-4.0) | nothing |
| long1800/skinny64_nt_cold_bf5_p2 | f5 | 1298 | -0.22 | 9.6 | 0.87 step | 122 | HBM mJ per dispatch -0.0645 (-4.5), dram_gbps +12.2 (+4.2), clk_mhz[5] -4.7 (-3.6), socket mJ per dispatch -0.552 (-3.5), clk_mhz[4] -3.97 (-3.5), XCD mJ per dispatch -0.35 (-3.3) | nothing |
| long1800/skinny64_nt_cold_bf5_p2 | f5 | 1420 | +0.26 | 11.2 | 0.51 step | 380 (end) | clk_mhz[4] +4.43 (+4.1), clk_mhz[2] +3.91 (+3.8), dram_gbps -9.85 (-3.5), clk_mhz[5] +4.07 (+3.3), clk_mhz max +3.03 (+3.2), clk_mhz[1] +3.98 (+3.1) | nothing |
| long1800/skinny64_nt_cold_bf5_p3 | f5 | 61 | -0.57 | 25.1 | 1.09 step | 799 | dram_gbps +36 (+14.5), hbm_w +0.859 (+10.6), HBM mJ per dispatch -0.16 (-10.0), aid_w +0.763 (+8.9), ppt0_limit_mhz -2.75 (-8.4), XCD mJ per dispatch -0.871 (-8.1) | nothing |
| long1800/skinny64_nt_cold_bf5_p3 | f5 | 860 | +0.36 | 16.1 | 1.12 step | 365 | dram_gbps -24.7 (-10.2), hbm_w -0.59 (-7.3), HBM mJ per dispatch +0.109 (+7.2), socket mJ per dispatch +0.889 (+6.8), aid_w -0.543 (-6.5), XCD mJ per dispatch +0.5 (+4.8) | nothing |
| long1800/skinny64_nt_cold_bf5_p3 | f5 | 1225 | -0.32 | 14.3 | 0.73 step | 575 (end) | dram_gbps +15.4 (+6.1), hbm_w +0.404 (+5.0), HBM mJ per dispatch -0.06 (-3.6), aid_w +0.312 (+3.6), socket mJ per dispatch -0.462 (-3.5), DRAM MB per dispatch +0.035 (+3.4) | nothing |

## Runs without a shift

long1800/read1g_cold_bf5_p1 (SE 0.007%)

## How often each channel moved with a step

Over the shifts of kind step: how many had |z| >= 3 in that channel, and the median z (signed by the direction of the time shift, so a channel that always rises when time rises has a positive median).

| channel | steps with abs z >= 3 | median signed z |
|---|---|---|
| dram_gbps | 21 / 42 | -3.0 |
| HBM mJ per dispatch | 19 / 42 | +2.5 |
| hbm_w | 19 / 42 | -2.9 |
| aid_w | 18 / 42 | -2.7 |
| socket mJ per dispatch | 12 / 42 | +1.7 |
| XCD mJ per dispatch | 10 / 42 | +2.1 |
| hbm_max_c | 10 / 42 | -0.4 |
| clk_mhz[4] | 9 / 42 | +1.3 |
| clk_mhz max | 8 / 42 | +1.3 |
| clk_mhz[1] | 8 / 42 | +1.2 |
| clk_mhz[5] | 8 / 42 | +1.3 |
| clk_mhz min | 7 / 42 | +1.5 |
| clk_mhz[2] | 7 / 42 | +1.0 |
| clk_mhz[7] | 7 / 42 | +1.3 |
| hbm_c min | 7 / 42 | -0.5 |
| hbm_c[2] | 7 / 42 | -0.5 |
| hbm_c[3] | 7 / 42 | -0.5 |
| xcd_c max | 7 / 42 | -0.5 |
| xcd_c[0] | 7 / 42 | -0.5 |
| xcd_w | 7 / 42 | -1.3 |
| clk_mhz[0] | 6 / 42 | +1.2 |
| clk_mhz[3] | 6 / 42 | +1.5 |
| clk_mhz[6] | 6 / 42 | +1.0 |
| ppt0_limit_mhz | 5 / 42 | +0.0 |
| socket_power_smoothed_w | 5 / 42 | -1.5 |
| socket_w | 5 / 42 | -1.5 |
| hbm_c max | 4 / 42 | -0.6 |
| hbm_c[0] | 4 / 42 | -0.6 |
| hbm_c[1] | 4 / 42 | -0.6 |
| DRAM MB per dispatch | 3 / 42 | -0.7 |
| ppt_frac | 3 / 42 | +0.0 |
| busy_min | 2 / 42 | -0.0 |
| xcd_c min | 2 / 42 | -0.5 |
| xcd_c[1] | 2 / 42 | -0.5 |
| aid_c max | 1 / 42 | -0.4 |
| aid_c min | 1 / 42 | -0.4 |
| aid_c[0] | 1 / 42 | -0.5 |
| aid_c[1] | 1 / 42 | -0.4 |
| socket_c | 1 / 42 | -0.4 |
| aid_c[2] | 0 / 42 | -0.3 |
| aid_c[3] | 0 / 42 | -0.1 |
