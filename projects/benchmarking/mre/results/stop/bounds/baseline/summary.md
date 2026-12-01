# Stop-rule bounds

Directories: long, long900, consistency. 168 runs. Error: window mean / own steady (last 60 s) - 1, %. Windows overlapping the steady window are left out. Start class from the data: cold = idle at least 30 s (or cooled, first on its GPU), b2b = less, preheat = 30 s gemm_pb straight before.

## Runs per start class

| kernel | cold: runs (gap, socket C in 1st s) | preheat: runs (gap, socket C in 1st s) |
|---|---|---|
| gemm_pb | 6 (, 43-46 C) | 16 (gap 0-0 s, 62-76 C) |
| gemm_lp | 4 (, 42-43 C) | 16 (gap 0-0 s, 59-70 C) |
| gemm_short | 4 (, 43-45 C) | 16 (gap 0-0 s, 60-75 C) |
| skinny64 | 4 (, 40-41 C) | 16 (gap 0-0 s, 59-72 C) |
| gemm_short_pb | 6 (, 44-46 C) | 16 (gap 0-0 s, 62-74 C) |
| skinny64_nt | 6 (, 42-44 C) | 16 (gap 0-0 s, 59-72 C) |
| read1g | 4 (, 39-41 C) | 16 (gap 0-0 s, 59-70 C) |
| read64 | 6 (, 41-43 C) | 16 (gap 0-0 s, 59-70 C) |

## Error envelope (min to max, %)

| kernel | class | runs | 0-1 s | 0-4 s | 0-10 s | 10-20 s | 10-40 s | 20-40 s | 30-60 s | 40-60 s | 60-90 s | 60-120 s | 120-180 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | cold | 6 | -1.13 to -0.70 | -1.22 to -0.79 | -0.95 to -0.73 | -0.83 to -0.45 | -0.53 to -0.37 | -0.48 to -0.32 | -0.34 to -0.18 | -0.33 to -0.15 | -0.28 to -0.11 | -0.25 to -0.09 | -0.09 to +0.00 |
| gemm_lp | cold | 4 | -0.24 to +0.10 | -0.16 to +0.11 | -0.17 to +0.07 | -0.08 to +0.21 | +0.01 to +0.02 | -0.08 to +0.06 | -0.01 to +0.05 | -0.02 to +0.09 | -0.03 to +0.07 | -0.02 to +0.06 | -0.01 to +0.03 |
| gemm_short | cold | 4 | -0.02 to +0.13 | -0.09 to +0.07 | -0.12 to +0.04 | -0.04 to +0.01 | -0.05 to +0.03 | -0.06 to +0.03 | -0.04 to +0.00 | -0.06 to -0.01 | -0.04 to +0.02 | -0.04 to +0.02 | -0.03 to +0.02 |
| skinny64 | cold | 4 | +0.05 to +0.35 | +0.09 to +0.28 | +0.08 to +0.26 | +0.13 to +0.29 | +0.10 to +0.30 | +0.08 to +0.31 | +0.09 to +0.28 | +0.11 to +0.28 | +0.08 to +0.28 | +0.09 to +0.28 | -0.04 to +0.21 |
| gemm_short_pb | cold | 6 | -0.57 to -0.18 | -0.66 to -0.28 | -0.60 to -0.25 | -0.46 to -0.17 | -0.39 to -0.15 | -0.37 to -0.15 | -0.31 to -0.12 | -0.28 to -0.10 | -0.23 to -0.08 | -0.22 to -0.05 | -0.18 to -0.01 |
| skinny64_nt | cold | 6 | -0.38 to +0.22 | -0.40 to +0.55 | -0.40 to +0.51 | -0.50 to +0.30 | -0.49 to +0.28 | -0.49 to +0.27 | -0.52 to +0.21 | -0.51 to +0.22 | -0.57 to +0.21 | -0.54 to +0.26 | -0.52 to +0.10 |
| read1g | cold | 4 | -0.01 to +0.28 | +0.00 to +0.30 | -0.00 to +0.22 | +0.01 to +0.17 | +0.02 to +0.09 | +0.02 to +0.05 | -0.02 to +0.06 | -0.05 to +0.06 | -0.06 to +0.07 | -0.05 to +0.06 | +0.01 to +0.03 |
| read64 | cold | 6 | -1.21 to +0.23 | -1.11 to +0.46 | -1.00 to +0.28 | -0.75 to +0.14 | -0.90 to +0.16 | -0.98 to +0.22 | -0.76 to +0.32 | -0.62 to +0.32 | -0.80 to +0.18 | -0.83 to +0.20 | -0.90 to +0.23 |
| **worst abs, all kernels (n)** | cold |  | 1.21 (40) | 1.22 (40) | 1.00 (40) | 0.83 (40) | 0.90 (40) | 0.98 (40) | 0.76 (40) | 0.62 (40) | 0.80 (40) | 0.83 (40) | 0.90 (40) |
| gemm_pb | preheat | 16 | -0.77 to +0.20 | -0.72 to +0.03 | -0.77 to -0.08 | -0.60 to -0.02 | -0.45 to +0.03 | -0.38 to +0.05 | -0.32 to +0.01 | -0.32 to +0.01 | -0.25 to -0.00 | -0.20 to +0.01 | -0.13 to +0.02 |
| gemm_lp | preheat | 16 | +0.00 to +0.24 | -0.03 to +0.26 | -0.05 to +0.21 | -0.00 to +0.20 |  |  |  |  |  |  |  |
| gemm_short | preheat | 16 | -0.15 to +0.26 | -0.10 to +0.10 | -0.11 to +0.10 | -0.07 to +0.24 |  |  |  |  |  |  |  |
| skinny64 | preheat | 16 | -0.26 to +0.38 | -0.25 to +0.24 | -0.24 to +0.22 | -0.20 to +0.20 | -0.19 to +0.20 | -0.19 to +0.20 | -0.17 to +0.18 | -0.19 to +0.18 | -0.20 to +0.12 | -0.11 to +0.11 |  |
| gemm_short_pb | preheat | 16 | -0.36 to +0.63 | -0.45 to +0.12 | -0.43 to +0.05 | -0.42 to +0.02 | -0.38 to +0.05 | -0.36 to +0.06 | -0.31 to +0.06 | -0.30 to +0.06 | -0.30 to +0.09 | -0.29 to +0.07 | -0.22 to +0.07 |
| skinny64_nt | preheat | 16 | -0.27 to +0.31 | -0.25 to +0.29 | -0.22 to +0.26 | -0.28 to +0.22 | -0.33 to +0.19 | -0.36 to +0.20 | -0.28 to +0.12 | -0.24 to +0.12 | -0.23 to +0.11 | -0.30 to +0.08 |  |
| read1g | preheat | 16 | -0.13 to +0.48 | -0.11 to +0.24 | -0.09 to +0.17 | -0.06 to +0.15 |  |  |  |  |  |  |  |
| read64 | preheat | 16 | -0.78 to +0.37 | -0.77 to +0.31 | -0.77 to +0.35 | -0.64 to +0.28 |  |  |  |  |  |  |  |
| **worst abs, all kernels (n)** | preheat |  | 0.78 (128) | 0.77 (128) | 0.77 (128) | 0.64 (128) | 0.45 (64) | 0.38 (64) | 0.32 (64) | 0.32 (64) | 0.30 (64) | 0.30 (54) | 0.22 (32) |

## Rules

Each run is tested on every listed window of 10 s or more starting at or after the discard. p: 1/(n+1), the exceedance probability for the next run if none of n failed.

| rule | claim | n | violations | worst | p |
|---|---|---|---|---|---|
| R1 | discard 10 s, within 1.0% | 168 | 0 | -0.98 (long900/read64_r1, 20-40 s) | 0.006 |
| R2a | discard 20 s, within 0.5% | 44 | 0 | -0.48 (long900/gemm_pb_r0, 20-40 s) | 0.022 |
| R2b | discard 60 s, within 0.25% | 44 | 2 | -0.30 (consistency/gemm_short_pb_b75_p3, 60-90 s) | 0.022 |
| R2c | discard 120 s, within 0.1% | 44 | 5 | -0.22 (consistency/gemm_short_pb_b75_p3, 120-180 s) | 0.022 |
| R3 (preheat) | inside the cold envelope | 128 | 81 | outside by 0.90 | 0.008 |
- R2b violation: long900/gemm_pb_r0, 60-90 s, -0.28%
- R2b violation: consistency/gemm_short_pb_b75_p3, 60-90 s, -0.30%
- R2c violation: long900/gemm_short_pb_r0, 120-180 s, -0.11%
- R2c violation: long900/gemm_short_pb_r1, 120-180 s, -0.18%
- R2c violation: consistency/gemm_pb_b15_p3, 120-180 s, -0.13%
- R2c violation: consistency/gemm_pb_b95_p0, 120-180 s, -0.11%
- R2c violation: consistency/gemm_short_pb_b75_p3, 120-180 s, -0.22%
- R3 (preheat): consistency/gemm_lp_b15_p1, 0-4 s at +0.15%, outside by 0.04 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_b75_p0, 0-1 s at +0.12%, outside by 0.01 (1 windows outside)
- R3 (preheat): consistency/gemm_lp_b75_p1, 0-10 s at +0.19%, outside by 0.12 (2 windows outside)
- R3 (preheat): consistency/gemm_lp_b75_p2, 0-1 s at +0.16%, outside by 0.06 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_b75_p3, 0-10 s at +0.09%, outside by 0.02 (1 windows outside)
- R3 (preheat): consistency/gemm_lp_b95_p0, 0-4 s at +0.25%, outside by 0.14 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_b95_p1, 0-4 s at +0.26%, outside by 0.15 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_b95_p2, 0-1 s at +0.18%, outside by 0.07 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_b95_p3, 0-4 s at +0.21%, outside by 0.10 (2 windows outside)
- R3 (preheat): consistency/gemm_lp_bf5_p2, 0-1 s at +0.23%, outside by 0.12 (3 windows outside)
- R3 (preheat): consistency/gemm_lp_bf5_p3, 0-4 s at +0.26%, outside by 0.15 (3 windows outside)
- R3 (preheat): consistency/gemm_pb_b15_p0, 0-1 s at -0.05%, outside by 0.65 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_b15_p1, 0-4 s at -0.21%, outside by 0.58 (11 windows outside)
- R3 (preheat): consistency/gemm_pb_b15_p2, 0-4 s at -0.16%, outside by 0.63 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_b15_p3, 0-1 s at +0.20%, outside by 0.90 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_b75_p0, 0-1 s at +0.08%, outside by 0.78 (6 windows outside)
- R3 (preheat): consistency/gemm_pb_b75_p1, 0-1 s at -0.00%, outside by 0.70 (11 windows outside)
- R3 (preheat): consistency/gemm_pb_b75_p2, 0-4 s at -0.25%, outside by 0.54 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_b75_p3, 0-4 s at -0.08%, outside by 0.71 (11 windows outside)
- R3 (preheat): consistency/gemm_pb_b95_p0, 0-4 s at -0.72%, outside by 0.07 (2 windows outside)
- R3 (preheat): consistency/gemm_pb_b95_p1, 0-10 s at -0.20%, outside by 0.54 (9 windows outside)
- R3 (preheat): consistency/gemm_pb_b95_p2, 0-4 s at -0.10%, outside by 0.69 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_b95_p3, 0-4 s at -0.26%, outside by 0.53 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_bf5_p0, 0-4 s at +0.03%, outside by 0.82 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_bf5_p1, 0-1 s at -0.07%, outside by 0.63 (11 windows outside)
- R3 (preheat): consistency/gemm_pb_bf5_p2, 0-4 s at -0.08%, outside by 0.71 (10 windows outside)
- R3 (preheat): consistency/gemm_pb_bf5_p3, 0-10 s at -0.25%, outside by 0.48 (8 windows outside)
- R3 (preheat): consistency/gemm_short_b15_p1, 0-1 s at -0.08%, outside by 0.06 (3 windows outside)
- R3 (preheat): consistency/gemm_short_b15_p3, 10-20 s at +0.24%, outside by 0.22 (3 windows outside)
- R3 (preheat): consistency/gemm_short_b75_p1, 10-20 s at +0.04%, outside by 0.03 (1 windows outside)
- R3 (preheat): consistency/gemm_short_b75_p2, 0-4 s at +0.10%, outside by 0.03 (2 windows outside)
- R3 (preheat): consistency/gemm_short_b95_p0, 10-20 s at -0.06%, outside by 0.02 (2 windows outside)
- R3 (preheat): consistency/gemm_short_b95_p2, 0-4 s at +0.10%, outside by 0.03 (4 windows outside)
- R3 (preheat): consistency/gemm_short_b95_p3, 0-1 s at -0.14%, outside by 0.11 (2 windows outside)
- R3 (preheat): consistency/gemm_short_bf5_p0, 0-1 s at -0.05%, outside by 0.03 (1 windows outside)
- R3 (preheat): consistency/gemm_short_bf5_p1, 0-10 s at +0.07%, outside by 0.02 (3 windows outside)
- R3 (preheat): consistency/gemm_short_bf5_p2, 0-1 s at -0.15%, outside by 0.12 (2 windows outside)
- R3 (preheat): consistency/gemm_short_bf5_p3, 0-1 s at +0.26%, outside by 0.14 (4 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b15_p0, 0-4 s at -0.17%, outside by 0.11 (5 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b15_p1, 0-10 s at +0.00%, outside by 0.25 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b15_p2, 0-4 s at -0.03%, outside by 0.24 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b15_p3, 0-1 s at +0.07%, outside by 0.25 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b75_p0, 0-1 s at +0.63%, outside by 0.81 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b75_p1, 0-1 s at +0.05%, outside by 0.24 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b75_p2, 0-1 s at +0.31%, outside by 0.49 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b75_p3, 60-120 s at -0.29%, outside by 0.07 (5 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b95_p0, 0-4 s at -0.06%, outside by 0.22 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b95_p1, 0-4 s at -0.04%, outside by 0.24 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b95_p2, 0-4 s at +0.07%, outside by 0.35 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_b95_p3, 0-10 s at -0.10%, outside by 0.15 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_bf5_p0, 0-4 s at -0.11%, outside by 0.16 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_bf5_p1, 0-4 s at +0.05%, outside by 0.33 (11 windows outside)
- R3 (preheat): consistency/gemm_short_pb_bf5_p2, 0-1 s at +0.04%, outside by 0.22 (10 windows outside)
- R3 (preheat): consistency/gemm_short_pb_bf5_p3, 0-4 s at -0.12%, outside by 0.16 (11 windows outside)
- R3 (preheat): consistency/read1g_b75_p0, 10-20 s at -0.00%, outside by 0.01 (1 windows outside)
- R3 (preheat): consistency/read1g_b75_p3, 0-1 s at +0.48%, outside by 0.20 (1 windows outside)
- R3 (preheat): consistency/read1g_b95_p0, 10-20 s at -0.00%, outside by 0.01 (1 windows outside)
- R3 (preheat): consistency/read1g_b95_p1, 0-1 s at -0.13%, outside by 0.13 (4 windows outside)
- R3 (preheat): consistency/read1g_b95_p2, 10-20 s at +0.00%, outside by 0.00 (1 windows outside)
- R3 (preheat): consistency/read1g_b95_p3, 0-1 s at -0.06%, outside by 0.06 (1 windows outside)
- R3 (preheat): consistency/read1g_bf5_p2, 10-20 s at -0.02%, outside by 0.03 (1 windows outside)
- R3 (preheat): consistency/read1g_bf5_p3, 0-1 s at -0.11%, outside by 0.11 (4 windows outside)
- R3 (preheat): consistency/read64_b15_p0, 10-20 s at +0.28%, outside by 0.14 (1 windows outside)
- R3 (preheat): consistency/read64_b95_p1, 0-1 s at +0.37%, outside by 0.14 (3 windows outside)
- R3 (preheat): consistency/skinny64_b15_p0, 60-120 s at -0.01%, outside by 0.10 (3 windows outside)
- R3 (preheat): consistency/skinny64_b15_p1, 40-60 s at -0.02%, outside by 0.12 (10 windows outside)
- R3 (preheat): consistency/skinny64_b15_p2, 60-90 s at -0.05%, outside by 0.13 (8 windows outside)
- R3 (preheat): consistency/skinny64_b15_p3, 0-4 s at -0.25%, outside by 0.34 (10 windows outside)
- R3 (preheat): consistency/skinny64_b75_p0, 40-60 s at -0.05%, outside by 0.16 (9 windows outside)
- R3 (preheat): consistency/skinny64_b75_p1, 0-1 s at -0.26%, outside by 0.31 (10 windows outside)
- R3 (preheat): consistency/skinny64_b75_p2, 10-20 s at +0.11%, outside by 0.02 (1 windows outside)
- R3 (preheat): consistency/skinny64_b75_p3, 0-1 s at -0.16%, outside by 0.21 (10 windows outside)
- R3 (preheat): consistency/skinny64_b95_p0, 10-20 s at -0.09%, outside by 0.22 (9 windows outside)
- R3 (preheat): consistency/skinny64_b95_p1, 60-90 s at -0.03%, outside by 0.10 (7 windows outside)
- R3 (preheat): consistency/skinny64_b95_p2, 10-20 s at -0.10%, outside by 0.23 (10 windows outside)
- R3 (preheat): consistency/skinny64_b95_p3, 0-10 s at -0.16%, outside by 0.24 (10 windows outside)
- R3 (preheat): consistency/skinny64_bf5_p0, 60-120 s at +0.02%, outside by 0.07 (9 windows outside)
- R3 (preheat): consistency/skinny64_bf5_p1, 10-20 s at -0.03%, outside by 0.16 (10 windows outside)
- R3 (preheat): consistency/skinny64_bf5_p2, 30-60 s at -0.05%, outside by 0.14 (10 windows outside)
- R3 (preheat): consistency/skinny64_bf5_p3, 60-90 s at -0.10%, outside by 0.18 (4 windows outside)
- R3 (preheat): consistency/skinny64_nt_b15_p3, 0-1 s at +0.31%, outside by 0.09 (1 windows outside)
- R1 on cold starts only: 0 of 40, worst -0.98 (long900/read64_r1, 20-40 s)
- R1 on preheat starts only: 0 of 128, worst -0.64 (consistency/read64_b15_p2, 10-20 s)
- R2a on cold starts only: 0 of 12, worst -0.48 (long900/gemm_pb_r0, 20-40 s)
- R2a on preheat starts only: 0 of 32, worst -0.38 (consistency/gemm_pb_b95_p0, 20-40 s)
- R2b on cold starts only: 1 of 12, worst -0.28 (long900/gemm_pb_r0, 60-90 s)
- R2b on preheat starts only: 1 of 32, worst -0.30 (consistency/gemm_short_pb_b75_p3, 60-90 s)
- R2c on cold starts only: 2 of 12, worst -0.18 (long900/gemm_short_pb_r1, 120-180 s)
- R2c on preheat starts only: 3 of 32, worst -0.22 (consistency/gemm_short_pb_b75_p3, 120-180 s)

## Mean error by start class, and the cold minus b2b gap (%)

| kernel | window s | cold | preheat | cold - b2b |
|---|---|---|---|---|
| gemm_pb | 0-1 | -0.88 | -0.18 | NaN |
| gemm_pb | 0-4 | -1.00 | -0.21 | NaN |
| gemm_pb | 0-10 | -0.86 | -0.23 | NaN |
| gemm_pb | 10-20 | -0.56 | -0.16 | NaN |
| gemm_pb | 10-40 | -0.44 | -0.13 | NaN |
| gemm_pb | 20-40 | -0.38 | -0.12 | NaN |
| gemm_pb | 30-60 | -0.27 | -0.09 | NaN |
| gemm_pb | 40-60 | -0.23 | -0.09 | NaN |
| gemm_pb | 60-90 | -0.16 | -0.08 | NaN |
| gemm_pb | 60-120 | -0.13 | -0.07 | NaN |
| gemm_pb | 120-180 | -0.04 | -0.03 | NaN |
| gemm_lp | 0-1 | -0.04 | +0.12 | NaN |
| gemm_lp | 0-4 | -0.04 | +0.12 | NaN |
| gemm_lp | 0-10 | -0.05 | +0.09 | NaN |
| gemm_lp | 10-20 | +0.02 | +0.08 | NaN |
| gemm_lp | 10-40 | +0.02 | NaN | NaN |
| gemm_lp | 20-40 | +0.02 | NaN | NaN |
| gemm_lp | 30-60 | +0.01 | NaN | NaN |
| gemm_lp | 40-60 | +0.02 | NaN | NaN |
| gemm_lp | 60-90 | +0.01 | NaN | NaN |
| gemm_lp | 60-120 | +0.02 | NaN | NaN |
| gemm_lp | 120-180 | +0.02 | NaN | NaN |
| gemm_short | 0-1 | +0.03 | +0.00 | NaN |
| gemm_short | 0-4 | -0.02 | +0.00 | NaN |
| gemm_short | 0-10 | -0.03 | -0.01 | NaN |
| gemm_short | 10-20 | -0.02 | -0.00 | NaN |
| gemm_short | 10-40 | -0.02 | NaN | NaN |
| gemm_short | 20-40 | -0.03 | NaN | NaN |
| gemm_short | 30-60 | -0.02 | NaN | NaN |
| gemm_short | 40-60 | -0.03 | NaN | NaN |
| gemm_short | 60-90 | -0.01 | NaN | NaN |
| gemm_short | 60-120 | -0.01 | NaN | NaN |
| gemm_short | 120-180 | -0.00 | NaN | NaN |
| skinny64 | 0-1 | +0.18 | +0.05 | NaN |
| skinny64 | 0-4 | +0.18 | +0.01 | NaN |
| skinny64 | 0-10 | +0.19 | +0.01 | NaN |
| skinny64 | 10-20 | +0.22 | -0.00 | NaN |
| skinny64 | 10-40 | +0.21 | -0.02 | NaN |
| skinny64 | 20-40 | +0.20 | -0.02 | NaN |
| skinny64 | 30-60 | +0.20 | -0.02 | NaN |
| skinny64 | 40-60 | +0.21 | -0.01 | NaN |
| skinny64 | 60-90 | +0.17 | -0.03 | NaN |
| skinny64 | 60-120 | +0.18 | -0.01 | NaN |
| skinny64 | 120-180 | +0.11 | NaN | NaN |
| gemm_short_pb | 0-1 | -0.40 | +0.04 | NaN |
| gemm_short_pb | 0-4 | -0.51 | -0.08 | NaN |
| gemm_short_pb | 0-10 | -0.47 | -0.08 | NaN |
| gemm_short_pb | 10-20 | -0.33 | -0.09 | NaN |
| gemm_short_pb | 10-40 | -0.28 | -0.07 | NaN |
| gemm_short_pb | 20-40 | -0.26 | -0.06 | NaN |
| gemm_short_pb | 30-60 | -0.20 | -0.05 | NaN |
| gemm_short_pb | 40-60 | -0.18 | -0.05 | NaN |
| gemm_short_pb | 60-90 | -0.14 | -0.03 | NaN |
| gemm_short_pb | 60-120 | -0.12 | -0.03 | NaN |
| gemm_short_pb | 120-180 | -0.07 | -0.02 | NaN |
| skinny64_nt | 0-1 | -0.05 | -0.07 | NaN |
| skinny64_nt | 0-4 | +0.05 | -0.05 | NaN |
| skinny64_nt | 0-10 | +0.05 | -0.05 | NaN |
| skinny64_nt | 10-20 | -0.04 | -0.07 | NaN |
| skinny64_nt | 10-40 | -0.08 | -0.05 | NaN |
| skinny64_nt | 20-40 | -0.09 | -0.04 | NaN |
| skinny64_nt | 30-60 | -0.13 | -0.03 | NaN |
| skinny64_nt | 40-60 | -0.14 | -0.03 | NaN |
| skinny64_nt | 60-90 | -0.18 | -0.06 | NaN |
| skinny64_nt | 60-120 | -0.16 | -0.04 | NaN |
| skinny64_nt | 120-180 | -0.21 | NaN | NaN |
| read1g | 0-1 | +0.09 | +0.09 | NaN |
| read1g | 0-4 | +0.10 | +0.07 | NaN |
| read1g | 0-10 | +0.07 | +0.06 | NaN |
| read1g | 10-20 | +0.07 | +0.03 | NaN |
| read1g | 10-40 | +0.05 | NaN | NaN |
| read1g | 20-40 | +0.04 | NaN | NaN |
| read1g | 30-60 | +0.01 | NaN | NaN |
| read1g | 40-60 | +0.00 | NaN | NaN |
| read1g | 60-90 | +0.01 | NaN | NaN |
| read1g | 60-120 | +0.01 | NaN | NaN |
| read1g | 120-180 | +0.02 | NaN | NaN |
| read64 | 0-1 | -0.66 | -0.24 | NaN |
| read64 | 0-4 | -0.52 | -0.25 | NaN |
| read64 | 0-10 | -0.45 | -0.20 | NaN |
| read64 | 10-20 | -0.34 | -0.11 | NaN |
| read64 | 10-40 | -0.28 | NaN | NaN |
| read64 | 20-40 | -0.25 | NaN | NaN |
| read64 | 30-60 | -0.21 | NaN | NaN |
| read64 | 40-60 | -0.20 | NaN | NaN |
| read64 | 60-90 | -0.19 | NaN | NaN |
| read64 | 60-120 | -0.16 | NaN | NaN |
| read64 | 120-180 | -0.20 | NaN | NaN |

## Spread between processes (pooled within GPU)

SD of steady values, and per window: SD of the window value / SD of the window error / mean error (all %). Crossover: the first window whose error SD is below the steady SD. * window overlaps the steady window of some runs.

| kernel | class | runs / GPUs | SD steady | 0-1 s | 0-4 s | 0-10 s | 10-20 s | 10-40 s | 20-40 s | 30-60 s | 40-60 s | 60-90 s | 60-120 s | 120-180 s | crossover |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemm_pb | cold | 6 / 2 | 0.11 | 0.17 / 0.18 / -0.88 | 0.15 / 0.18 / -1.00 | 0.13 / 0.09 / -0.86 | 0.14 / 0.15 / -0.56 | 0.05 / 0.07 / -0.44 | 0.07 / 0.07 / -0.38 | 0.06 / 0.06 / -0.27 | 0.07 / 0.07 / -0.23 | 0.05 / 0.07 / -0.16 | 0.06 / 0.07 / -0.13 | 0.10 / 0.03 / -0.04 | 0-10 |
| gemm_lp | cold | 4 / 2 | 0.38 | 0.42 / 0.19 / -0.04 | 0.35 / 0.14 / -0.04 | 0.34 / 0.12 / -0.05 | 0.35 / 0.03 / +0.02 | 0.37 / 0.01 / +0.02 | 0.39 / 0.01 / +0.02 | 0.35 / 0.03 / +0.01 | 0.37 / 0.01 / +0.02 | 0.33 / 0.05 / +0.01 | 0.36 / 0.04 / +0.02 | 0.39 / 0.02 / +0.02 | 0-1 |
| gemm_short | cold | 4 / 2 | 1.34 | 1.33 / 0.03 / +0.03 | 1.31 / 0.05 / -0.02 | 1.29 / 0.05 / -0.03 | 1.35 / 0.02 / -0.02 | 1.33 / 0.01 / -0.02 | 1.32 / 0.01 / -0.03 | 1.33 / 0.02 / -0.02 | 1.35 / 0.03 / -0.03 | 1.32 / 0.03 / -0.01 | 1.33 / 0.03 / -0.01 | 1.32 / 0.03 / -0.00 | 0-1 |
| skinny64 | cold | 4 / 2 | 0.36 | 0.47 / 0.12 / +0.18 | 0.43 / 0.10 / +0.18 | 0.38 / 0.05 / +0.19 | 0.38 / 0.06 / +0.22 | 0.41 / 0.05 / +0.21 | 0.42 / 0.06 / +0.20 | 0.40 / 0.04 / +0.20 | 0.40 / 0.04 / +0.21 | 0.44 / 0.09 / +0.17 | 0.44 / 0.10 / +0.18 | 0.43 / 0.10 / +0.11 | 0-1 |
| gemm_short_pb | cold | 6 / 2 | 0.25 | 0.17 / 0.13 / -0.40 | 0.18 / 0.09 / -0.51 | 0.22 / 0.08 / -0.47 | 0.25 / 0.09 / -0.33 | 0.22 / 0.07 / -0.28 | 0.21 / 0.06 / -0.26 | 0.22 / 0.07 / -0.20 | 0.22 / 0.08 / -0.18 | 0.22 / 0.06 / -0.14 | 0.21 / 0.06 / -0.12 | 0.22 / 0.06 / -0.07 | 0-1 |
| skinny64_nt | cold | 6 / 2 | 0.23 | 0.26 / 0.23 / -0.05 | 0.33 / 0.41 / +0.05 | 0.32 / 0.38 / +0.05 | 0.30 / 0.28 / -0.04 | 0.29 / 0.27 / -0.08 | 0.29 / 0.26 / -0.09 | 0.29 / 0.30 / -0.13 | 0.30 / 0.31 / -0.14 | 0.35 / 0.33 / -0.18 | 0.36 / 0.32 / -0.16 | 0.32 / 0.26 / -0.21 | none |
| read1g | cold | 4 / 2 | 0.21 | 0.24 / 0.04 / +0.09 | 0.18 / 0.03 / +0.10 | 0.18 / 0.03 / +0.07 | 0.19 / 0.03 / +0.07 | 0.19 / 0.02 / +0.05 | 0.20 / 0.01 / +0.04 | 0.17 / 0.04 / +0.01 | 0.16 / 0.05 / +0.00 | 0.17 / 0.07 / +0.01 | 0.17 / 0.06 / +0.01 | 0.21 / 0.01 / +0.02 | 0-1 |
| read64 | cold | 6 / 2 | 0.26 | 0.16 / 0.35 / -0.66 | 0.19 / 0.37 / -0.52 | 0.25 / 0.38 / -0.45 | 0.24 / 0.35 / -0.34 | 0.26 / 0.43 / -0.28 | 0.30 / 0.48 / -0.25 | 0.27 / 0.43 / -0.21 | 0.24 / 0.39 / -0.20 | 0.26 / 0.41 / -0.19 | 0.29 / 0.42 / -0.16 | 0.29 / 0.38 / -0.20 | none |
| gemm_pb | preheat | 16 / 4 | 0.16 | 0.28 / 0.21 / -0.18 | 0.25 / 0.17 / -0.21 | 0.27 / 0.18 / -0.23 | 0.28 / 0.16 / -0.16 | 0.23 / 0.11 / -0.13 | 0.21 / 0.10 / -0.12 | 0.20 / 0.09 / -0.09 | 0.20 / 0.09 / -0.09 | 0.17 / 0.07 / -0.08 | 0.17 / 0.06 / -0.07 | 0.16 / 0.04 / -0.03 | 10-40 |
| gemm_lp | preheat | 16 / 4 | 0.18 | 0.17 / 0.07 / +0.12 | 0.19 / 0.09 / +0.12 | 0.18 / 0.07 / +0.09 | 0.21 / 0.06 / +0.08 | 0.18 / 0.03 / +0.05* | 0.17 / 0.04 / +0.03* | 0.19 / 0.01 / +0.01* | 0.22 / 0.05 / +0.01* | 0.18 / 0.01 / -0.01* |  |  | 0-1 |
| gemm_short | preheat | 16 / 4 | 0.44 | 0.45 / 0.11 / +0.00 | 0.44 / 0.07 / +0.00 | 0.42 / 0.07 / -0.01 | 0.42 / 0.08 / -0.00 | 0.43 / 0.04 / +0.00* | 0.44 / 0.03 / +0.00* | 0.45 / 0.01 / +0.00* | 0.45 / 0.02 / -0.00* | 0.57 / 0.01 / -0.00* |  |  | 0-1 |
| skinny64 | preheat | 16 / 4 | 0.18 | 0.17 / 0.18 / +0.05 | 0.16 / 0.14 / +0.01 | 0.17 / 0.14 / +0.01 | 0.15 / 0.12 / -0.00 | 0.14 / 0.11 / -0.02 | 0.13 / 0.11 / -0.02 | 0.13 / 0.10 / -0.02 | 0.13 / 0.10 / -0.01 | 0.15 / 0.08 / -0.03 | 0.16 / 0.05 / -0.01* | 0.17 / 0.00 / +0.00* | 0-1 |
| gemm_short_pb | preheat | 16 / 4 | 0.22 | 0.34 / 0.22 / +0.04 | 0.26 / 0.14 / -0.08 | 0.26 / 0.12 / -0.08 | 0.24 / 0.11 / -0.09 | 0.25 / 0.10 / -0.07 | 0.26 / 0.10 / -0.06 | 0.24 / 0.08 / -0.05 | 0.24 / 0.08 / -0.05 | 0.25 / 0.09 / -0.03 | 0.24 / 0.08 / -0.03 | 0.23 / 0.06 / -0.02 | 0-1 |
| skinny64_nt | preheat | 16 / 4 | 0.25 | 0.28 / 0.17 / -0.07 | 0.28 / 0.15 / -0.05 | 0.26 / 0.13 / -0.05 | 0.27 / 0.13 / -0.07 | 0.26 / 0.13 / -0.05 | 0.26 / 0.15 / -0.04 | 0.26 / 0.10 / -0.03 | 0.28 / 0.09 / -0.03 | 0.27 / 0.10 / -0.06 | 0.27 / 0.09 / -0.05* | 0.27 / 0.00 / -0.00* | 0-1 |
| read1g | preheat | 16 / 4 | 0.27 | 0.29 / 0.12 / +0.09 | 0.26 / 0.07 / +0.07 | 0.26 / 0.06 / +0.06 | 0.28 / 0.06 / +0.03 | 0.27 / 0.05 / +0.02* | 0.27 / 0.05 / +0.02* | 0.27 / 0.03 / +0.01* | 0.26 / 0.02 / +0.01* | 0.17 / 0.00 / +0.00* |  |  | 0-1 |
| read64 | preheat | 16 / 4 | 0.22 | 0.26 / 0.34 / -0.24 | 0.27 / 0.33 / -0.25 | 0.28 / 0.34 / -0.20 | 0.21 / 0.26 / -0.11 | 0.17 / 0.19 / -0.06* | 0.18 / 0.17 / -0.04* | 0.22 / 0.07 / -0.02* | 0.25 / 0.07 / -0.01* |  |  |  | 10-40 |

## Block noise over the steady part

Steady part: the last 120 s (runs under 600 s) or from 300 s on. SD of b-second block means (% of their mean), mean over runs (min to max); r: neighbour correlation of the block means, mean over runs.

| kernel | runs | 1 s | 2 s | 5 s | 10 s | 20 s | 30 s | 60 s |
|---|---|---|---|---|---|---|---|---|
| gemm_pb | 22 | 0.134 (0.077-0.209), r +0.47 | 0.116 (0.056-0.187), r +0.48 | 0.097 (0.040-0.164), r +0.26 | 0.078 (0.035-0.131), r -0.20 | 0.050 (0.024-0.076), r -0.43 | 0.023 (0.006-0.049), r -0.11 | 0.037 (0.034-0.039), r +0.38 |
| gemm_lp | 20 | 0.111 (0.079-0.137), r +0.45 | 0.096 (0.062-0.129), r +0.48 | 0.084 (0.046-0.129), r +0.27 | 0.071 (0.029-0.115), r -0.21 | 0.046 (0.039-0.060), r -0.64 | 0.016 (0.006-0.025), r -0.16 |  |
| gemm_short | 20 | 0.075 (0.046-0.111), r +0.37 | 0.063 (0.038-0.101), r +0.31 | 0.051 (0.031-0.092), r +0.15 | 0.042 (0.015-0.104), r -0.27 | 0.021 (0.015-0.024), r -0.42 | 0.008 (0.002-0.018), r -0.11 |  |
| skinny64 | 20 | 0.101 (0.059-0.197), r +0.26 | 0.081 (0.043-0.174), r +0.23 | 0.061 (0.025-0.153), r +0.19 | 0.052 (0.011-0.143), r +0.03 | 0.039 (0.005-0.095), r -0.27 | 0.037 (0.005-0.133), r -0.22 |  |
| gemm_short_pb | 22 | 0.079 (0.054-0.178), r +0.17 | 0.061 (0.042-0.146), r +0.23 | 0.044 (0.029-0.127), r +0.18 | 0.035 (0.017-0.118), r +0.11 | 0.028 (0.010-0.115), r +0.00 | 0.023 (0.006-0.107), r -0.06 | 0.028 (0.010-0.047), r +0.09 |
| skinny64_nt | 22 | 0.146 (0.085-0.405), r +0.34 | 0.125 (0.055-0.399), r +0.42 | 0.109 (0.031-0.395), r +0.42 | 0.100 (0.022-0.389), r +0.26 | 0.090 (0.010-0.387), r -0.03 | 0.101 (0.009-0.379), r -0.06 | 0.288 (0.198-0.378), r +0.64 |
| read1g | 20 | 0.057 (0.038-0.117), r +0.15 | 0.044 (0.025-0.108), r +0.07 | 0.031 (0.014-0.106), r -0.04 | 0.023 (0.004-0.095), r -0.04 | 0.016 (0.008-0.030), r +0.16 | 0.016 (0.009-0.029), r +0.04 |  |
| read64 | 22 | 0.171 (0.071-0.305), r +0.54 | 0.154 (0.062-0.293), r +0.52 | 0.131 (0.033-0.281), r +0.28 | 0.110 (0.033-0.260), r +0.07 | 0.174 (0.090-0.254), r +0.14 | 0.158 (0.092-0.244), r -0.02 | 0.129 (0.097-0.160), r +0.19 |

## Cycle check

Strongest sinusoid (4 s to half the stretch) in the detrended 1 s means, from 120 s on (runs under 600 s) or from 300 s on, and the correlation of the detrended 1 s means with the slowest XCD clock. Per kernel and GPU: median period (min to max), share of the variance (min to max), clock correlation (min to max).

| kernel | GPU | runs | period s | share | corr with slowest clock |
|---|---|---|---|---|---|
| gemm_pb | 0000:15:00.0 | 4 | 33.2 (31.5-47.8) | 9-17% | -0.75 to -0.61 |
| gemm_pb | 0000:75:00.0 | 4 | 33.2 (32.9-33.4) | 31-62% | -0.82 to -0.72 |
| gemm_pb | 0000:95:00.0 | 4 | 33.8 (11.0-34.5) | 18-32% | -0.90 to -0.81 |
| gemm_pb | 0000:e5:00.0 | 1 | 33.4 (33.4-33.4) | 22-22% | -0.88 to -0.88 |
| gemm_pb | 0000:f5:00.0 | 9 | 33.7 (33.1-33.9) | 22-54% | -0.94 to -0.88 |
| gemm_lp | 0000:15:00.0 | 4 | 14.6 (4.0-22.5) | 6-19% | -0.24 to +0.28 |
| gemm_lp | 0000:75:00.0 | 4 | 15.8 (8.9-22.5) | 12-19% | -0.38 to +0.22 |
| gemm_lp | 0000:95:00.0 | 4 | 9.9 (6.3-22.5) | 13-24% | -0.22 to +0.60 |
| gemm_lp | 0000:e5:00.0 | 1 | 33.7 (33.7-33.7) | 57-57% | +0.57 to +0.57 |
| gemm_lp | 0000:f5:00.0 | 7 | 22.5 (5.7-33.1) | 8-72% | -0.19 to +0.82 |
| gemm_short | 0000:15:00.0 | 4 | 22.0 (9.7-22.5) | 18-32% | -0.14 to +0.01 |
| gemm_short | 0000:75:00.0 | 4 | 13.4 (5.3-22.0) | 13-24% | +0.05 to +0.51 |
| gemm_short | 0000:95:00.0 | 4 | 10.3 (6.1-16.3) | 15-22% | -0.38 to +0.35 |
| gemm_short | 0000:e5:00.0 | 1 | 33.7 (33.7-33.7) | 27-27% | +0.04 to +0.04 |
| gemm_short | 0000:f5:00.0 | 7 | 22.5 (4.1-33.4) | 11-33% | -0.24 to +0.42 |
| skinny64 | 0000:15:00.0 | 4 | 6.5 (6.0-12.1) | 10-19% | -0.24 to +0.19 |
| skinny64 | 0000:75:00.0 | 4 | 20.7 (8.6-45.0) | 15-22% | -0.26 to +0.35 |
| skinny64 | 0000:95:00.0 | 4 | 8.4 (4.2-35.7) | 7-18% | -0.49 to -0.13 |
| skinny64 | 0000:e5:00.0 | 1 | 39.1 (39.1-39.1) | 5-5% | +0.09 to +0.09 |
| skinny64 | 0000:f5:00.0 | 7 | 32.7 (5.1-81.3) | 8-17% | -0.58 to +0.18 |
| gemm_short_pb | 0000:15:00.0 | 4 | 11.8 (6.7-33.3) | 5-7% | -0.69 to -0.59 |
| gemm_short_pb | 0000:75:00.0 | 4 | 34.0 (5.0-90.0) | 6-15% | -0.61 to -0.07 |
| gemm_short_pb | 0000:95:00.0 | 4 | 9.9 (5.0-10.0) | 6-12% | -0.78 to -0.32 |
| gemm_short_pb | 0000:e5:00.0 | 1 | 16.9 (16.9-16.9) | 13-13% | -0.60 to -0.60 |
| gemm_short_pb | 0000:f5:00.0 | 9 | 10.0 (5.1-33.4) | 5-36% | -0.83 to -0.37 |
| skinny64_nt | 0000:15:00.0 | 4 | 19.5 (6.4-44.5) | 10-19% | -0.04 to +0.37 |
| skinny64_nt | 0000:75:00.0 | 4 | 20.7 (4.7-40.6) | 7-15% | -0.06 to +0.40 |
| skinny64_nt | 0000:95:00.0 | 4 | 24.0 (20.0-44.5) | 9-22% | -0.04 to +0.09 |
| skinny64_nt | 0000:e5:00.0 | 1 | 82.6 (82.6-82.6) | 13-13% | +0.40 to +0.40 |
| skinny64_nt | 0000:f5:00.0 | 9 | 72.9 (10.0-300.0) | 7-34% | +0.17 to +0.57 |
| read1g | 0000:15:00.0 | 4 | 7.7 (4.9-19.2) | 11-25% | -0.36 to +0.04 |
| read1g | 0000:75:00.0 | 4 | 7.5 (4.7-17.8) | 14-32% | -0.22 to +0.13 |
| read1g | 0000:95:00.0 | 4 | 4.8 (4.2-7.3) | 12-27% | -0.45 to -0.14 |
| read1g | 0000:e5:00.0 | 1 | 9.9 (9.9-9.9) | 9-9% | -0.22 to -0.22 |
| read1g | 0000:f5:00.0 | 7 | 5.8 (4.9-10.0) | 9-18% | -0.71 to -0.11 |
| read64 | 0000:15:00.0 | 4 | 14.7 (5.0-19.0) | 18-25% | -0.55 to +0.03 |
| read64 | 0000:75:00.0 | 4 | 16.4 (9.2-22.0) | 17-31% | -0.13 to +0.64 |
| read64 | 0000:95:00.0 | 4 | 16.3 (10.4-22.0) | 12-21% | -0.04 to +0.38 |
| read64 | 0000:e5:00.0 | 1 | 90.0 (90.0-90.0) | 30-30% | +0.37 to +0.37 |
| read64 | 0000:f5:00.0 | 9 | 42.2 (5.9-190.4) | 10-40% | -0.27 to +0.29 |
