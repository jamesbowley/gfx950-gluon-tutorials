# Chosen address sets through the GEMM's load shape (MI355X, L2-resident)

2048 programs x 4 warps; per step 8 warp instructions of 8 rows x 128 B; 16 steps x 8 reps; mean of 3 processes (min to max). tag max: lines on the busiest tag RAM per instruction; channels: distinct L2 channels per instruction; pages: distinct 4 KiB pages per instruction. Ratio to tag2 (the even set).

| set | us | / tag2 | tag max | channels | pages |
|---|---|---|---|---|---|
| tag2 | 63.6 (63.5 to 63.8) | 1.000 | 2.00 | 8.00 | 8.00 |
| tag3 | 62.4 (62.2 to 62.6) | 0.981 | 3.00 | 8.00 | 8.00 |
| tag4 | 63.2 (63.1 to 63.3) | 0.993 | 4.00 | 8.00 | 8.00 |
| tag8 | 72.3 (72.1 to 72.5) | 1.137 | 8.00 | 8.00 | 8.00 |
| chan8 | 63.7 (63.7 to 63.8) | 1.001 | 2.00 | 8.00 | 8.00 |
| chan4 | 71.0 (70.8 to 71.2) | 1.116 | 2.00 | 4.00 | 8.00 |
| chan2 | 80.1 (80.0 to 80.2) | 1.259 | 2.00 | 2.00 | 8.00 |
| chan1 | 84.0 (83.9 to 84.0) | 1.319 | 2.00 | 1.00 | 8.00 |
| page8 | 63.9 (63.7 to 64.0) | 1.003 | 2.00 | 8.00 | 8.00 |
| page1 | 64.1 (63.9 to 64.2) | 1.007 | 2.00 | 7.12 | 1.00 |
| pair_same | 64.4 (64.2 to 64.5) | 1.011 | 4.00 | 8.00 | 8.00 |
| pair_comp | 63.9 (63.9 to 64.1) | 1.004 | 4.00 | 8.00 | 8.00 |
| stride_16384 | 60.5 (60.4 to 60.5) | 0.950 | 2.00 | 8.00 | 8.00 |
| stride_16512 | 79.8 (79.8 to 79.9) | 1.255 | 3.69 | 2.19 | 8.00 |
| stride_16640 | 60.7 (60.6 to 60.7) | 0.953 | 3.06 | 8.00 | 8.00 |
| stride_16896 | 64.6 (64.6 to 64.7) | 1.016 | 3.62 | 6.00 | 8.00 |
| stride_14336 | 61.6 (61.5 to 61.6) | 0.967 | 3.53 | 4.98 | 8.00 |
| stride_14464 | 74.6 (74.4 to 74.8) | 1.172 | 3.58 | 6.44 | 8.00 |
| stride_3072 | 62.9 (62.8 to 62.9) | 0.988 | 3.77 | 5.56 | 8.00 |
| stride_3200 | 64.0 (63.9 to 64.2) | 1.006 | 3.69 | 7.16 | 8.00 |

Stride calibration against the GEMM (128x128, time / unpadded 16 KiB):

| stride | probe / 16384 |
|---|---|
| 16384 | 1.000 |
| 16512 | 1.321 |
| 16640 | 1.004 |
| 16896 | 1.069 |
| 14336 | 1.018 |
| 14464 | 1.234 |
| 3072 | 1.040 |
| 3200 | 1.059 |

## Decision

- Sets that move time by more than 5% against the even set: tag8 +13.7%, chan4 +11.6%, chan2 +25.9%, chan1 +31.9%.
- A property reproduces the GEMM's 10-30% padding cost only if its sets move time by that much.
