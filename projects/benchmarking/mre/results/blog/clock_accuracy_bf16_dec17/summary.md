# How accurately can the clock be measured? (MI355X)

GPU 0000:95:00.0, amdgpu 6.19.14.31400100. Reference: the kernel's own clock, from s_memtime / s_memrealtime read by every workgroup at its start and after its last stores, grouped by XCD (HW_REG_XCC_ID). Each method is compared with it over the same 60 s of back-to-back graph replays. 'mean' compares the mean over the eight XCDs, 'slowest' the slowest XCD with the slowest XCD.

## What the stamps cost

| kernel | stamped us | original us | stamped vs original % (95%) |
|---|---|---|---|
| gemm_pb_bf16 | 174.058 | 173.839 | +0.126 (0.076) |
| gemm_lp_bf16 | 137.358 | 136.834 | +0.383 (0.073) |

## Each method against the kernel's own clock

| condition | reference MHz (mean / slowest XCD) | fw_acc mean / slowest % | fw_smoothed mean / slowest % | gpu_metrics mean / slowest % | amd-smi mean / slowest % |
|---|---|---|---|---|---|
| pb_randn_bf16 | 1770.8 / 1703.2 | +1.28 / +0.88 | +1.34 / +0.94 | +1.34 / +0.94 | +1.92 / +1.66 |
| pb_zeros_bf16 | 2265.9 / 2236.4 | +0.11 / -0.26 | +0.12 / -0.25 | +0.12 / -0.25 | +0.27 / -0.07 |
| lp_randn_bf16 | 2314.3 / 2279.7 | +0.08 / +0.09 | +0.09 / +0.10 | +0.09 / +0.10 | +0.13 / +0.17 |
| pb_gaps_bf16 | 1921.9 / 1733.7 | +15.81 / +23.87 | +15.83 / +23.90 | +15.83 / +23.90 | +15.94 / +24.04 |
| pb_neighbour_bf16 | 1885.5 / 1778.1 | +14.69 / +19.17 | +14.71 / +19.20 | +14.71 / +19.20 | +14.92 / +19.48 |

## fw_acc replay by replay

Each sampled replay (one period of the ring, 4 to 12 ms) against the firmware's 1 ms windows inside it, per XCD.

| condition | replays | bias % | SD % | 95th percentile of the error % |
|---|---|---|---|---|
| pb_randn_bf16 | 1191 | +1.25 | 0.94 | 2.82 |
| pb_zeros_bf16 | 1150 | +0.10 | 0.37 | 0.81 |
| lp_randn_bf16 | 1138 | +0.09 | 0.08 | 0.22 |
| pb_gaps_bf16 | 1112 | +15.94 | 4.38 | 23.86 |
| pb_neighbour_bf16 | 1115 | +14.69 | 2.04 | 19.22 |

## Readings 1 s apart: how many are needed

The mean of N single readings taken 1 s apart (sliding over the run), against the reference: bias, and the 95th percentile of the absolute error.

| condition | method | N | mean: bias % | mean: 95th pct % | slowest: bias % | slowest: 95th pct % |
|---|---|---|---|---|---|---|
| pb_randn_bf16 | gpu_metrics | 1 | +1.79 | 1.62 | +1.47 | 1.34 |
| pb_randn_bf16 | gpu_metrics | 5 | +1.40 | 1.53 | +1.02 | 1.12 |
| pb_randn_bf16 | gpu_metrics | 10 | +1.35 | 1.46 | +0.96 | 1.01 |
| pb_randn_bf16 | gpu_metrics | 30 | +1.32 | 1.32 | +0.93 | 0.93 |
| pb_randn_bf16 | fw_smoothed | 1 | +1.85 | 1.62 | +1.54 | 1.36 |
| pb_randn_bf16 | fw_smoothed | 5 | +1.41 | 1.55 | +1.03 | 1.10 |
| pb_randn_bf16 | fw_smoothed | 10 | +1.36 | 1.50 | +0.97 | 0.98 |
| pb_randn_bf16 | fw_smoothed | 30 | +1.32 | 1.33 | +0.93 | 0.92 |
| pb_zeros_bf16 | gpu_metrics | 1 | +0.21 | 0.41 | -0.15 | 0.38 |
| pb_zeros_bf16 | gpu_metrics | 5 | +0.13 | 0.31 | -0.24 | 0.34 |
| pb_zeros_bf16 | gpu_metrics | 10 | +0.12 | 0.28 | -0.25 | 0.33 |
| pb_zeros_bf16 | gpu_metrics | 30 | +0.14 | 0.17 | -0.26 | 0.30 |
| pb_zeros_bf16 | fw_smoothed | 1 | +0.21 | 0.41 | -0.15 | 0.37 |
| pb_zeros_bf16 | fw_smoothed | 5 | +0.13 | 0.32 | -0.24 | 0.35 |
| pb_zeros_bf16 | fw_smoothed | 10 | +0.12 | 0.28 | -0.25 | 0.33 |
| pb_zeros_bf16 | fw_smoothed | 30 | +0.14 | 0.17 | -0.26 | 0.30 |
| lp_randn_bf16 | gpu_metrics | 1 | +0.14 | 0.20 | +0.17 | 0.14 |
| lp_randn_bf16 | gpu_metrics | 5 | +0.10 | 0.16 | +0.12 | 0.14 |
| lp_randn_bf16 | gpu_metrics | 10 | +0.10 | 0.14 | +0.11 | 0.13 |
| lp_randn_bf16 | gpu_metrics | 30 | +0.09 | 0.09 | +0.10 | 0.10 |
| lp_randn_bf16 | fw_smoothed | 1 | +0.14 | 0.20 | +0.17 | 0.15 |
| lp_randn_bf16 | fw_smoothed | 5 | +0.10 | 0.16 | +0.11 | 0.13 |
| lp_randn_bf16 | fw_smoothed | 10 | +0.09 | 0.13 | +0.11 | 0.13 |
| lp_randn_bf16 | fw_smoothed | 30 | +0.09 | 0.09 | +0.10 | 0.10 |
| pb_gaps_bf16 | gpu_metrics | 1 | +15.94 | 16.19 | +24.08 | 24.36 |
| pb_gaps_bf16 | gpu_metrics | 5 | +15.82 | 16.11 | +23.92 | 24.20 |
| pb_gaps_bf16 | gpu_metrics | 10 | +15.83 | 16.09 | +23.89 | 24.08 |
| pb_gaps_bf16 | gpu_metrics | 30 | +15.86 | 16.01 | +23.87 | 23.91 |
| pb_gaps_bf16 | fw_smoothed | 1 | +15.97 | 16.18 | +24.11 | 24.31 |
| pb_gaps_bf16 | fw_smoothed | 5 | +15.84 | 16.13 | +23.94 | 24.20 |
| pb_gaps_bf16 | fw_smoothed | 10 | +15.84 | 16.11 | +23.91 | 24.06 |
| pb_gaps_bf16 | fw_smoothed | 30 | +15.87 | 16.01 | +23.89 | 23.90 |
| pb_neighbour_bf16 | gpu_metrics | 1 | +14.90 | 14.95 | +19.42 | 19.28 |
| pb_neighbour_bf16 | gpu_metrics | 5 | +14.74 | 14.90 | +19.24 | 19.30 |
| pb_neighbour_bf16 | gpu_metrics | 10 | +14.72 | 14.87 | +19.21 | 19.29 |
| pb_neighbour_bf16 | gpu_metrics | 30 | +14.73 | 14.80 | +19.21 | 19.27 |
| pb_neighbour_bf16 | fw_smoothed | 1 | +14.90 | 14.95 | +19.42 | 19.31 |
| pb_neighbour_bf16 | fw_smoothed | 5 | +14.74 | 14.90 | +19.24 | 19.29 |
| pb_neighbour_bf16 | fw_smoothed | 10 | +14.72 | 14.86 | +19.21 | 19.29 |
| pb_neighbour_bf16 | fw_smoothed | 30 | +14.73 | 14.80 | +19.21 | 19.27 |

## Which clock turns time into cycles

Dispatch time (latest end minus earliest start, 100 MHz clock) times a clock, against the cycles of the workgroup that finished last (s_memtime).

| condition | last workgroup's cycles | time x stamp mean % | time x stamp slowest % | time x fw mean % | time x fw slowest % | XCD of the last workgroup |
|---|---|---|---|---|---|---|
| pb_randn_bf16 | 291,253 | +4.42 | +0.44 | +5.76 | +1.32 | [0, 2791, 33, 7748, 3, 25004, 0, 2533] |
| pb_zeros_bf16 | 322,321 | +1.58 | +0.26 | +1.70 | +0.00 | [2, 4256, 100, 18891, 4, 9196, 13, 4338] |
| lp_randn_bf16 | 306,795 | +1.75 | +0.23 | +1.84 | +0.33 | [1476, 4724, 59219, 44538, 2100, 6741, 13576, 13290] |
| pb_gaps_bf16 | 292,318 | +10.72 | -0.12 | +28.23 | +23.72 | [15, 287, 1, 27, 0, 378, 14, 34862] |
| pb_neighbour_bf16 | 293,395 | +5.94 | -0.10 | +21.49 | +19.06 | [0, 0, 0, 6, 0, 9, 0, 35665] |

## Per-XCD reference clocks

| condition | XCD 0-7 MHz (stamps) | fw_acc per XCD % |
|---|---|---|
| pb_randn_bf16 | 1818, 1753, 1773, 1730, 1767, 1703, 1854, 1768 | +1.5, +1.3, +1.3, +1.1, +1.2, +0.9, +1.4, +1.5 |
| pb_zeros_bf16 | 2297, 2265, 2250, 2236, 2283, 2247, 2290, 2260 | +0.2, +0.3, -0.3, -0.3, +0.2, +0.3, +0.2, +0.2 |
| lp_randn_bf16 | 2339, 2316, 2291, 2280, 2338, 2316, 2326, 2309 | +0.1, +0.1, +0.1, +0.1, +0.1, +0.1, +0.1, +0.1 |
| pb_gaps_bf16 | 1937, 1858, 2038, 1988, 2037, 1966, 1819, 1734 | +15.3, +18.4, +11.5, +13.3, +11.7, +14.4, +19.7, +23.9 |
| pb_neighbour_bf16 | 1950, 1867, 1921, 1873, 1952, 1873, 1869, 1778 | +12.6, +15.2, +13.4, +14.6, +12.6, +14.9, +15.5, +19.2 |

## Runs

- pb_randn_bf16: 1191 sampled replays, 32 launches per replay, 6.1 ms per replay; gpu_metrics v[1218, 1, 9] (5026 distinct tables in 57292 reads)
- pb_zeros_bf16: 1150 sampled replays, 32 launches per replay, 4.8 ms per replay; gpu_metrics v[1218, 1, 9] (5027 distinct tables in 57307 reads)
- lp_randn_bf16: 1138 sampled replays, 128 launches per replay, 17.7 ms per replay; gpu_metrics v[1218, 1, 9] (5026 distinct tables in 57291 reads)
- pb_gaps_bf16: 1112 sampled replays, 40 launches per replay, 13.6 ms per replay; gpu_metrics v[1218, 1, 9] (5027 distinct tables in 57335 reads)
- pb_neighbour_bf16: 1115 sampled replays, 544 launches per replay, 11.1 ms per replay; gpu_metrics v[1218, 1, 9] (5027 distinct tables in 57324 reads)
