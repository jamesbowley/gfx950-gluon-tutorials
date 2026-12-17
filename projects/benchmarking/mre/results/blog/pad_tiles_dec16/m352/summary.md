# Tile and padding fill on DeepSeek V4's split LM head (MI355X)

clamp: padded rows copy the last real row (as shipped); mask: padded rows are zero-filled. Outputs are checked to be identical.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## m352

DeepSeek V4 LM head split two ways: M 352 x N 64640 x K 4096, BF16, AITER Gluon a16w16.

Run `m352` on 0000:05:00.0 (amd-smi 0): warm-up settled after 80 s (4 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 196.040 | baseline | baseline | 1660 | 1609 | 1500 | 2000 | 1401 | 699 | 206 | 1.00 | 59.7 | 2991 |
| 256x256_mask | 4 | 187.017 | -4.60 (0.21) | +1.58 (0.69) | 1767 | 1710 | 1500 | 2000 | 1401 | 690 | 211 | 1.00 | 60.6 | 3135 |
| 128x256_clamp | 4 | 191.992 | -2.06 (0.13) | +10.55 (0.36) | 1874 | 1830 | 1500 | 2000 | 1401 | 704 | 208 | 1.00 | 59.9 | 3066 |
| 128x256_mask | 4 | 191.254 | -2.44 (0.15) | +12.26 (0.36) | 1910 | 1869 | 1500 | 2000 | 1401 | 703 | 208 | 1.00 | 59.9 | 3078 |

![m352](fig_m352_m352.png)

Run `m352_sclk1500` on 0000:05:00.0 (amd-smi 0): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 248.316 | baseline | baseline | 1264 | 1240 | 1500 | 2000 | 1003 | 431 | 182 | 0.00 | 48.7 | 2363 |
| 256x256_mask | 4 | 241.690 | -2.67 (0.03) | +0.01 (0.04) | 1299 | 1275 | 1500 | 2000 | 968 | 401 | 185 | 0.00 | 48.6 | 2427 |
| 128x256_clamp | 4 | 226.211 | -8.90 (0.03) | -7.29 (0.02) | 1286 | 1263 | 1500 | 2000 | 1014 | 415 | 192 | 0.00 | 48.8 | 2608 |
| 128x256_mask | 4 | 225.302 | -9.27 (0.02) | -7.17 (0.02) | 1293 | 1271 | 1500 | 2000 | 1005 | 407 | 192 | 0.00 | 48.7 | 2618 |

![m352](fig_m352_m352_sclk1500.png)

Run `m352_sclk1650` on 0000:05:00.0 (amd-smi 0): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 231.468 | baseline | baseline | 1373 | 1335 | 1500 | 2000 | 1092 | 490 | 190 | 0.00 | 50.1 | 2536 |
| 256x256_mask | 4 | 225.914 | -2.40 (0.04) | -0.05 (0.12) | 1406 | 1366 | 1500 | 2000 | 1050 | 452 | 192 | 0.00 | 49.7 | 2599 |
| 128x256_clamp | 4 | 213.270 | -7.86 (0.08) | -5.45 (0.09) | 1409 | 1369 | 1500 | 2000 | 1154 | 468 | 198 | 0.00 | 49.8 | 2763 |
| 128x256_mask | 4 | 212.394 | -8.24 (0.09) | -5.20 (0.07) | 1418 | 1377 | 1500 | 2000 | 1137 | 459 | 199 | 0.00 | 49.7 | 2774 |

![m352](fig_m352_m352_sclk1650.png)

Run `m352_sclk1700` on 0000:05:00.0 (amd-smi 0): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 226.248 | baseline | baseline | 1406 | 1371 | 1500 | 2000 | 1124 | 509 | 192 | 0.00 | 51.1 | 2593 |
| 256x256_mask | 4 | 218.297 | -3.51 (0.19) | -0.12 (0.32) | 1455 | 1431 | 1500 | 2000 | 1093 | 478 | 196 | 0.00 | 50.8 | 2687 |
| 128x256_clamp | 4 | 208.986 | -7.63 (0.10) | -5.06 (0.26) | 1445 | 1420 | 1500 | 2000 | 1074 | 484 | 200 | 0.01 | 50.6 | 2820 |
| 128x256_mask | 4 | 208.253 | -7.95 (0.12) | -4.83 (0.31) | 1454 | 1428 | 1500 | 2000 | 1073 | 475 | 201 | 0.00 | 50.3 | 2830 |

![m352](fig_m352_m352_sclk1700.png)

Run `m352_sclk1750` on 0000:05:00.0 (amd-smi 0): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 219.561 | baseline | baseline | 1447 | 1408 | 1500 | 2000 | 1188 | 553 | 195 | 0.00 | 53.0 | 2671 |
| 256x256_mask | 4 | 214.504 | -2.30 (0.07) | -0.23 (0.33) | 1477 | 1442 | 1500 | 2000 | 1143 | 508 | 197 | 0.00 | 52.4 | 2734 |
| 128x256_clamp | 4 | 206.471 | -5.96 (0.05) | -2.98 (0.38) | 1493 | 1454 | 1500 | 2000 | 1135 | 518 | 201 | 0.01 | 52.0 | 2854 |
| 128x256_mask | 4 | 205.670 | -6.33 (0.05) | -2.37 (0.22) | 1508 | 1464 | 1500 | 2000 | 1132 | 510 | 202 | 0.00 | 51.9 | 2865 |

![m352](fig_m352_m352_sclk1750.png)

Run `m352_sclk1800` on 0000:05:00.0 (amd-smi 0): warm-up settled after 101 s (5 rounds, PPT 0.74), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 198.127 | baseline | baseline | 1669 | 1581 | 1500 | 2000 | 1401 | 697 | 204 | 1.00 | 61.3 | 2959 |
| 256x256_mask | 4 | 185.915 | -6.16 (0.28) | -2.21 (0.50) | 1740 | 1705 | 1500 | 2000 | 1401 | 689 | 211 | 1.00 | 61.5 | 3153 |
| 128x256_clamp | 4 | 193.783 | -2.19 (0.40) | +3.20 (0.54) | 1761 | 1690 | 1500 | 2000 | 1355 | 662 | 207 | 0.53 | 59.8 | 3039 |
| 128x256_mask | 4 | 193.228 | -2.47 (0.40) | +3.29 (0.49) | 1768 | 1705 | 1500 | 2000 | 1337 | 649 | 207 | 0.40 | 59.2 | 3047 |

![m352](fig_m352_m352_sclk1800.png)

Run `m352_sclk2080` on 0000:05:00.0 (amd-smi 0): warm-up settled after 40 s (2 rounds, PPT 0.42), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 195.526 | baseline | baseline | 1660 | 1613 | 1500 | 2000 | 1402 | 700 | 207 | 1.00 | 58.7 | 3000 |
| 256x256_mask | 4 | 190.046 | -2.80 (0.17) | +0.96 (0.58) | 1725 | 1670 | 1500 | 2000 | 1350 | 655 | 209 | 0.44 | 58.4 | 3085 |
| 128x256_clamp | 4 | 196.819 | +0.66 (0.17) | +6.39 (0.24) | 1755 | 1714 | 1500 | 2000 | 1301 | 629 | 205 | 0.17 | 56.3 | 2991 |
| 128x256_mask | 4 | 196.483 | +0.49 (0.17) | +6.94 (0.27) | 1767 | 1727 | 1500 | 2000 | 1286 | 617 | 205 | 0.12 | 56.1 | 2996 |

![m352](fig_m352_m352_sclk2080.png)

