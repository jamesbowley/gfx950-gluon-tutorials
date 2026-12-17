# Tile and padding fill on DeepSeek V4's split LM head (MI355X)

clamp: padded rows copy the last real row (as shipped); mask: padded rows are zero-filled. Outputs are checked to be identical.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## m320

DeepSeek V4 LM head split two ways: M 320 x N 64640 x K 4096, BF16, AITER Gluon a16w16.

Run `m320` on 0000:75:00.0 (amd-smi 3): warm-up settled after 101 s (5 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 196.513 | baseline | baseline | 1649 | 1609 | 1500 | 2000 | 1401 | 701 | 204 | 1.00 | 61.0 | 2962 |
| 256x256_mask | 4 | 185.603 | -5.55 (0.21) | +2.10 (2.00) | 1782 | 1721 | 1500 | 2000 | 1401 | 695 | 210 | 1.00 | 61.2 | 3136 |
| 128x256_clamp | 4 | 188.631 | -4.01 (0.55) | +3.49 (0.48) | 1777 | 1736 | 1500 | 2000 | 1401 | 694 | 208 | 1.00 | 60.8 | 3096 |
| 128x256_mask | 4 | 185.950 | -5.38 (0.13) | +6.89 (0.18) | 1862 | 1790 | 1500 | 2000 | 1401 | 695 | 210 | 1.00 | 61.0 | 3141 |

![m320](fig_m320_m320.png)

Run `m320_sclk1500` on 0000:75:00.0 (amd-smi 3): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 255.080 | baseline | baseline | 1263 | 1203 | 1500 | 2000 | 991 | 436 | 178 | 0.00 | 46.4 | 2281 |
| 256x256_mask | 4 | 245.084 | -3.92 (0.07) | -0.85 (0.05) | 1303 | 1254 | 1500 | 2000 | 951 | 400 | 182 | 0.00 | 46.2 | 2374 |
| 128x256_clamp | 4 | 226.515 | -11.20 (0.05) | -10.08 (0.05) | 1279 | 1223 | 1500 | 2000 | 1017 | 427 | 191 | 0.00 | 46.5 | 2582 |
| 128x256_mask | 4 | 224.229 | -12.09 (0.10) | -10.06 (0.11) | 1292 | 1238 | 1500 | 2000 | 1000 | 411 | 192 | 0.00 | 46.4 | 2608 |

![m320](fig_m320_m320_sclk1500.png)

Run `m320_sclk1650` on 0000:75:00.0 (amd-smi 3): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 239.232 | baseline | baseline | 1366 | 1287 | 1500 | 2000 | 1067 | 487 | 182 | 0.00 | 48.1 | 2432 |
| 256x256_mask | 4 | 232.628 | -2.76 (0.05) | +0.01 (0.09) | 1405 | 1323 | 1500 | 2000 | 1015 | 441 | 185 | 0.00 | 47.0 | 2501 |
| 128x256_clamp | 4 | 213.555 | -10.73 (0.07) | -9.55 (0.08) | 1384 | 1308 | 1500 | 2000 | 1132 | 474 | 195 | 0.00 | 47.8 | 2736 |
| 128x256_mask | 4 | 211.226 | -11.71 (0.03) | -9.54 (0.05) | 1399 | 1327 | 1500 | 2000 | 1083 | 457 | 196 | 0.00 | 47.4 | 2766 |

![m320](fig_m320_m320_sclk1650.png)

Run `m320_sclk1700` on 0000:75:00.0 (amd-smi 3): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 231.569 | baseline | baseline | 1406 | 1333 | 1500 | 2000 | 1110 | 512 | 188 | 0.00 | 49.0 | 2512 |
| 256x256_mask | 4 | 222.136 | -4.07 (0.08) | -0.80 (0.12) | 1454 | 1393 | 1500 | 2000 | 1068 | 471 | 192 | 0.00 | 48.8 | 2618 |
| 128x256_clamp | 4 | 209.323 | -9.61 (0.04) | -8.06 (0.05) | 1430 | 1359 | 1500 | 2000 | 1037 | 493 | 198 | 0.00 | 48.6 | 2792 |
| 128x256_mask | 4 | 207.402 | -10.44 (0.07) | -7.84 (0.09) | 1446 | 1379 | 1500 | 2000 | 1042 | 475 | 199 | 0.02 | 48.1 | 2818 |

![m320](fig_m320_m320_sclk1700.png)

Run `m320_sclk1750` on 0000:75:00.0 (amd-smi 3): warm-up settled after 60 s (3 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 225.531 | baseline | baseline | 1446 | 1379 | 1500 | 2000 | 1160 | 548 | 188 | 0.00 | 51.4 | 2584 |
| 256x256_mask | 4 | 215.040 | -4.65 (0.18) | -1.52 (0.25) | 1493 | 1447 | 1500 | 2000 | 1131 | 508 | 194 | 0.00 | 50.3 | 2710 |
| 128x256_clamp | 4 | 203.630 | -9.71 (0.14) | -8.07 (0.24) | 1472 | 1424 | 1500 | 2000 | 1147 | 529 | 199 | 0.00 | 51.1 | 2870 |
| 128x256_mask | 4 | 201.911 | -10.47 (0.10) | -7.74 (0.20) | 1490 | 1443 | 1500 | 2000 | 1129 | 510 | 200 | 0.00 | 50.3 | 2894 |

![m320](fig_m320_m320_sclk1750.png)

Run `m320_sclk1800` on 0000:75:00.0 (amd-smi 3): warm-up settled after 80 s (4 rounds, PPT 0.93), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 196.054 | baseline | baseline | 1646 | 1604 | 1500 | 2000 | 1401 | 701 | 203 | 1.00 | 60.5 | 2967 |
| 256x256_mask | 4 | 183.438 | -6.44 (0.23) | -0.99 (0.39) | 1742 | 1718 | 1500 | 2000 | 1401 | 693 | 210 | 1.00 | 59.6 | 3170 |
| 128x256_clamp | 4 | 185.641 | -5.31 (0.20) | +0.12 (0.32) | 1741 | 1713 | 1500 | 2000 | 1402 | 688 | 209 | 1.00 | 59.6 | 3146 |
| 128x256_mask | 4 | 184.149 | -6.07 (0.21) | +1.58 (0.51) | 1781 | 1756 | 1500 | 2000 | 1384 | 677 | 209 | 0.80 | 59.0 | 3172 |

![m320](fig_m320_m320_sclk1800.png)

Run `m320_sclk2080` on 0000:75:00.0 (amd-smi 3): warm-up settled after 80 s (4 rounds, PPT 0.84), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 196.132 | baseline | baseline | 1645 | 1607 | 1500 | 2000 | 1401 | 701 | 203 | 1.00 | 59.9 | 2969 |
| 256x256_mask | 4 | 186.180 | -5.07 (0.42) | +1.97 (0.49) | 1767 | 1705 | 1500 | 2000 | 1378 | 680 | 209 | 0.72 | 61.3 | 3128 |
| 128x256_clamp | 4 | 187.135 | -4.59 (0.28) | +2.12 (0.24) | 1761 | 1730 | 1500 | 2000 | 1401 | 694 | 208 | 1.00 | 59.8 | 3122 |
| 128x256_mask | 4 | 185.465 | -5.44 (0.10) | +2.75 (0.16) | 1788 | 1720 | 1500 | 2000 | 1356 | 658 | 209 | 0.51 | 58.9 | 3150 |

![m320](fig_m320_m320_sclk2080.png)

