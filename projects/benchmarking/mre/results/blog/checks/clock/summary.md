# How accurately can the clock be measured? (MI355X)

GPU 0000:65:00.0, amdgpu 6.19.14.31400100. Reference: the kernel's own clock, from s_memtime / s_memrealtime read by every workgroup at its start and after its last stores, grouped by XCD (HW_REG_XCC_ID). Each method is compared with it over the same 60 s of back-to-back graph replays. 'mean' compares the mean over the eight XCDs, 'slowest' the slowest XCD with the slowest XCD.

## What the stamps cost

| kernel | stamped us | original us | stamped vs original % (95%) |
|---|---|---|---|
| gemm_pb | 222.844 | 222.516 | +0.147 (0.019) |
| gemm_lp | 138.532 | 138.001 | +0.385 (0.027) |

## Each method against the kernel's own clock

| condition | reference MHz (mean / slowest XCD) | fw_acc mean / slowest % | fw_smoothed mean / slowest % | gpu_metrics mean / slowest % | amd-smi mean / slowest % |
|---|---|---|---|---|---|
| pb_randn | 1387.5 / 1327.7 | +3.92 / +1.51 | +4.04 / +1.64 | +4.04 / +1.64 | +4.34 / +1.95 |
| pb_zeros | 2245.4 / 2210.4 | +0.16 / -0.16 | +0.17 / -0.14 | +0.17 / -0.14 | +0.20 / -0.09 |
| lp_randn | 2298.3 / 2259.2 | +0.11 / +0.11 | +0.12 / +0.12 | +0.12 / +0.12 | +0.14 / +0.15 |
| pb_gaps | 1375.6 / 1310.1 | +39.77 / +43.21 | +39.82 / +43.27 | +39.83 / +43.27 | +40.04 / +43.50 |
| pb_neighbour | 1368.7 / 1310.4 | +32.67 / +34.45 | +32.74 / +34.53 | +32.74 / +34.53 | +33.02 / +34.80 |
| lp_cap1400 | 1327.9 / 1314.0 | +0.18 / +0.14 | +0.19 / +0.15 | +0.19 / +0.15 | +0.24 / +0.21 |

## fw_acc replay by replay

Each sampled replay (one period of the ring, 4 to 12 ms) against the firmware's 1 ms windows inside it, per XCD.

| condition | replays | bias % | SD % | 95th percentile of the error % |
|---|---|---|---|---|
| pb_randn | 1058 | +3.85 | 1.46 | 6.17 |
| pb_zeros | 1141 | +0.14 | 0.41 | 1.00 |
| lp_randn | 1127 | +0.10 | 0.09 | 0.27 |
| pb_gaps | 988 | +39.95 | 2.76 | 44.55 |
| pb_neighbour | 1189 | +32.68 | 1.52 | 34.64 |
| lp_cap1400 | 1051 | +0.18 | 0.03 | 0.23 |

## Readings 1 s apart: how many are needed

The mean of N single readings taken 1 s apart (sliding over the run), against the reference: bias, and the 95th percentile of the absolute error.

| condition | method | N | mean: bias % | mean: 95th pct % | slowest: bias % | slowest: 95th pct % |
|---|---|---|---|---|---|---|
| pb_randn | gpu_metrics | 1 | +5.03 | 4.05 | +2.75 | 1.60 |
| pb_randn | gpu_metrics | 5 | +4.16 | 3.99 | +1.78 | 1.60 |
| pb_randn | gpu_metrics | 10 | +4.06 | 3.98 | +1.66 | 1.60 |
| pb_randn | gpu_metrics | 30 | +4.00 | 3.95 | +1.59 | 1.55 |
| pb_randn | fw_smoothed | 1 | +5.04 | 4.07 | +2.76 | 1.65 |
| pb_randn | fw_smoothed | 5 | +4.16 | 3.98 | +1.78 | 1.60 |
| pb_randn | fw_smoothed | 10 | +4.06 | 3.98 | +1.66 | 1.60 |
| pb_randn | fw_smoothed | 30 | +4.00 | 3.96 | +1.60 | 1.56 |
| pb_zeros | gpu_metrics | 1 | +0.26 | 0.35 | -0.05 | 0.29 |
| pb_zeros | gpu_metrics | 5 | +0.18 | 0.32 | -0.13 | 0.26 |
| pb_zeros | gpu_metrics | 10 | +0.17 | 0.29 | -0.14 | 0.24 |
| pb_zeros | gpu_metrics | 30 | +0.18 | 0.18 | -0.16 | 0.18 |
| pb_zeros | fw_smoothed | 1 | +0.26 | 0.35 | -0.05 | 0.28 |
| pb_zeros | fw_smoothed | 5 | +0.18 | 0.31 | -0.13 | 0.27 |
| pb_zeros | fw_smoothed | 10 | +0.17 | 0.29 | -0.14 | 0.24 |
| pb_zeros | fw_smoothed | 30 | +0.18 | 0.18 | -0.16 | 0.18 |
| lp_randn | gpu_metrics | 1 | +0.17 | 0.28 | +0.18 | 0.17 |
| lp_randn | gpu_metrics | 5 | +0.13 | 0.22 | +0.12 | 0.14 |
| lp_randn | gpu_metrics | 10 | +0.12 | 0.18 | +0.12 | 0.13 |
| lp_randn | gpu_metrics | 30 | +0.12 | 0.13 | +0.11 | 0.11 |
| lp_randn | fw_smoothed | 1 | +0.18 | 0.31 | +0.18 | 0.17 |
| lp_randn | fw_smoothed | 5 | +0.13 | 0.23 | +0.13 | 0.14 |
| lp_randn | fw_smoothed | 10 | +0.13 | 0.19 | +0.12 | 0.14 |
| lp_randn | fw_smoothed | 30 | +0.13 | 0.13 | +0.12 | 0.11 |
| pb_gaps | gpu_metrics | 1 | +40.30 | 39.92 | +43.80 | 43.42 |
| pb_gaps | gpu_metrics | 5 | +39.87 | 39.84 | +43.32 | 43.33 |
| pb_gaps | gpu_metrics | 10 | +39.82 | 39.82 | +43.26 | 43.31 |
| pb_gaps | gpu_metrics | 30 | +39.79 | 39.78 | +43.23 | 43.23 |
| pb_gaps | fw_smoothed | 1 | +40.33 | 39.93 | +43.84 | 43.43 |
| pb_gaps | fw_smoothed | 5 | +39.89 | 39.88 | +43.35 | 43.39 |
| pb_gaps | fw_smoothed | 10 | +39.84 | 39.85 | +43.29 | 43.34 |
| pb_gaps | fw_smoothed | 30 | +39.80 | 39.80 | +43.24 | 43.23 |
| pb_neighbour | gpu_metrics | 1 | +33.35 | 32.73 | +35.19 | 34.54 |
| pb_neighbour | gpu_metrics | 5 | +32.81 | 32.71 | +34.61 | 34.50 |
| pb_neighbour | gpu_metrics | 10 | +32.75 | 32.70 | +34.54 | 34.48 |
| pb_neighbour | gpu_metrics | 30 | +32.71 | 32.69 | +34.50 | 34.47 |
| pb_neighbour | fw_smoothed | 1 | +33.35 | 32.73 | +35.20 | 34.54 |
| pb_neighbour | fw_smoothed | 5 | +32.82 | 32.72 | +34.62 | 34.51 |
| pb_neighbour | fw_smoothed | 10 | +32.75 | 32.71 | +34.54 | 34.50 |
| pb_neighbour | fw_smoothed | 30 | +32.72 | 32.70 | +34.51 | 34.49 |
| lp_cap1400 | gpu_metrics | 1 | +0.27 | 0.21 | +0.25 | 0.23 |
| lp_cap1400 | gpu_metrics | 5 | +0.20 | 0.21 | +0.17 | 0.20 |
| lp_cap1400 | gpu_metrics | 10 | +0.19 | 0.20 | +0.16 | 0.18 |
| lp_cap1400 | gpu_metrics | 30 | +0.19 | 0.19 | +0.15 | 0.16 |
| lp_cap1400 | fw_smoothed | 1 | +0.27 | 0.21 | +0.24 | 0.21 |
| lp_cap1400 | fw_smoothed | 5 | +0.20 | 0.20 | +0.16 | 0.19 |
| lp_cap1400 | fw_smoothed | 10 | +0.19 | 0.20 | +0.15 | 0.17 |
| lp_cap1400 | fw_smoothed | 30 | +0.19 | 0.19 | +0.15 | 0.15 |

## Which clock turns time into cycles

Dispatch time (latest end minus earliest start, 100 MHz clock) times a clock, against the cycles of the workgroup that finished last (s_memtime).

| condition | last workgroup's cycles | time x stamp mean % | time x stamp slowest % | time x fw mean % | time x fw slowest % | XCD of the last workgroup |
|---|---|---|---|---|---|---|
| pb_randn | 291,115 | +4.21 | -0.28 | +8.30 | +1.23 | [0, 500, 0, 0, 0, 33356, 0, 0] |
| pb_zeros | 321,452 | +1.81 | +0.22 | +1.97 | +0.06 | [35, 3720, 732, 25304, 32, 3109, 141, 3439] |
| lp_randn | 306,535 | +2.22 | +0.48 | +2.33 | +0.59 | [5364, 7440, 31725, 65275, 2710, 13985, 8874, 8883] |
| pb_gaps | 291,120 | +4.73 | -0.25 | +46.38 | +42.85 | [0, 549, 0, 0, 0, 31067, 0, 0] |
| pb_neighbour | 291,055 | +4.16 | -0.28 | +38.18 | +34.07 | [0, 302, 0, 0, 3, 37743, 0, 0] |
| lp_cap1400 | 289,244 | +1.28 | +0.22 | +1.46 | +0.36 | [0, 1, 0, 34193, 286, 34763, 2916, 62369] |

## Per-XCD reference clocks

| condition | XCD 0-7 MHz (stamps) | fw_acc per XCD % |
|---|---|---|
| pb_randn | 1391, 1340, 1465, 1431, 1356, 1328, 1408, 1380 | +4.1, +2.3, +6.1, +5.2, +3.0, +1.5, +4.7, +4.0 |
| pb_zeros | 2275, 2237, 2234, 2210, 2267, 2236, 2265, 2239 | +0.3, +0.4, -0.2, -0.2, +0.2, +0.2, +0.2, +0.2 |
| lp_randn | 2321, 2296, 2277, 2259, 2319, 2296, 2318, 2299 | +0.1, +0.1, +0.1, +0.1, +0.1, +0.1, +0.1, +0.1 |
| pb_gaps | 1369, 1322, 1451, 1426, 1341, 1310, 1406, 1379 | +40.1, +42.6, +36.5, +37.6, +41.9, +43.2, +37.8, +39.2 |
| pb_neighbour | 1368, 1323, 1451, 1415, 1333, 1310, 1387, 1362 | +33.2, +34.1, +30.3, +31.0, +34.5, +34.5, +31.8, +32.3 |
| lp_cap1400 | 1350, 1330, 1335, 1324, 1324, 1317, 1329, 1314 | +0.2, +0.2, +0.2, +0.2, +0.2, +0.2, +0.2, +0.1 |

## Runs

- pb_randn: 1058 sampled replays, 32 launches per replay, 6.9 ms per replay; gpu_metrics v[1218, 1, 9] (5030 distinct tables in 57344 reads)
- pb_zeros: 1141 sampled replays, 32 launches per replay, 4.9 ms per replay; gpu_metrics v[1218, 1, 9] (5029 distinct tables in 57344 reads)
- lp_randn: 1127 sampled replays, 128 launches per replay, 17.9 ms per replay; gpu_metrics v[1218, 1, 9] (5029 distinct tables in 57340 reads)
- pb_gaps: 988 sampled replays, 40 launches per replay, 15.3 ms per replay; gpu_metrics v[1218, 1, 9] (5031 distinct tables in 57369 reads)
- pb_neighbour: 1189 sampled replays, 544 launches per replay, 12.8 ms per replay; gpu_metrics v[1218, 1, 9] (5027 distinct tables in 57328 reads)
- lp_cap1400: 1051 sampled replays, 128 launches per replay, 28.7 ms per replay; gpu_metrics v[1218, 1, 9] (5028 distinct tables in 57341 reads); perf level manual, OD_SCLK max 1400 MHz
