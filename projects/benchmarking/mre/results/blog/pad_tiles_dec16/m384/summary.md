# Tile and padding fill on DeepSeek V4's split LM head (MI355X)

clamp: padded rows copy the last real row (as shipped); mask: padded rows are zero-filled. Outputs are checked to be identical.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## m384

DeepSeek V4 LM head split two ways: M 384 x N 64640 x K 4096, BF16, AITER Gluon a16w16.

Run `m384` on 0000:65:00.0 (amd-smi 2): warm-up settled after 100 s (5 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 199.122 | baseline | baseline | 1627 | 1582 | 1500 | 2000 | 1401 | 708 | 207 | 1.00 | 62.9 | 2967 |
| 256x256_mask | 4 | 189.865 | -4.65 (0.11) | +0.89 (1.69) | 1721 | 1678 | 1500 | 2000 | 1401 | 699 | 212 | 1.00 | 61.2 | 3112 |
| 128x256_clamp | 4 | 191.910 | -3.62 (0.17) | +7.72 (0.25) | 1818 | 1774 | 1500 | 2000 | 1401 | 705 | 211 | 1.00 | 61.8 | 3092 |
| 128x256_mask | 4 | 191.811 | -3.67 (0.17) | +7.69 (0.32) | 1818 | 1778 | 1500 | 2000 | 1401 | 705 | 211 | 1.00 | 61.8 | 3093 |

![m384](fig_m384_m384.png)

Run `m384_sclk1500` on 0000:65:00.0 (amd-smi 2): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 255.526 | baseline | baseline | 1240 | 1201 | 1500 | 2000 | 1000 | 445 | 183 | 0.00 | 48.5 | 2315 |
| 256x256_mask | 4 | 250.782 | -1.86 (0.09) | +0.12 (0.10) | 1265 | 1224 | 1500 | 2000 | 970 | 417 | 185 | 0.00 | 48.3 | 2359 |
| 128x256_clamp | 4 | 229.376 | -10.23 (0.01) | -8.75 (0.04) | 1261 | 1223 | 1500 | 2000 | 1018 | 430 | 195 | 0.00 | 47.8 | 2589 |
| 128x256_mask | 4 | 229.353 | -10.24 (0.04) | -8.76 (0.05) | 1261 | 1223 | 1500 | 2000 | 1018 | 430 | 195 | 0.00 | 47.9 | 2589 |

![m384](fig_m384_m384_sclk1500.png)

Run `m384_sclk1650` on 0000:65:00.0 (amd-smi 2): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 239.260 | baseline | baseline | 1349 | 1290 | 1500 | 2000 | 1083 | 500 | 191 | 0.00 | 51.2 | 2471 |
| 256x256_mask | 4 | 232.322 | -2.90 (0.03) | -0.75 (0.03) | 1379 | 1328 | 1500 | 2000 | 1057 | 474 | 194 | 0.00 | 49.4 | 2545 |
| 128x256_clamp | 4 | 217.632 | -9.04 (0.05) | -7.17 (0.07) | 1377 | 1318 | 1500 | 2000 | 1104 | 481 | 200 | 0.00 | 50.3 | 2727 |
| 128x256_mask | 4 | 217.633 | -9.04 (0.05) | -7.17 (0.05) | 1377 | 1318 | 1500 | 2000 | 1103 | 481 | 200 | 0.00 | 50.3 | 2727 |

![m384](fig_m384_m384_sclk1650.png)

Run `m384_sclk1700` on 0000:65:00.0 (amd-smi 2): warm-up settled after 40 s (2 rounds, PPT 0.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 232.205 | baseline | baseline | 1382 | 1329 | 1500 | 2000 | 1118 | 522 | 193 | 0.00 | 52.5 | 2549 |
| 256x256_mask | 4 | 228.111 | -1.76 (0.10) | +0.41 (0.15) | 1412 | 1355 | 1500 | 2000 | 1082 | 490 | 195 | 0.00 | 52.3 | 2595 |
| 128x256_clamp | 4 | 212.969 | -8.28 (0.03) | -6.11 (0.04) | 1414 | 1364 | 1500 | 2000 | 1173 | 500 | 201 | 0.00 | 51.5 | 2787 |
| 128x256_mask | 4 | 212.925 | -8.30 (0.10) | -6.14 (0.14) | 1414 | 1364 | 1500 | 2000 | 1173 | 500 | 201 | 0.00 | 51.5 | 2788 |

![m384](fig_m384_m384_sclk1700.png)

Run `m384_sclk1750` on 0000:65:00.0 (amd-smi 2): warm-up settled after 40 s (2 rounds, PPT 0.05), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 227.174 | baseline | baseline | 1440 | 1360 | 1500 | 2000 | 1176 | 563 | 196 | 0.01 | 54.4 | 2604 |
| 256x256_mask | 4 | 220.568 | -2.91 (0.13) | +0.27 (0.38) | 1487 | 1401 | 1500 | 2000 | 1151 | 537 | 199 | 0.00 | 52.1 | 2681 |
| 128x256_clamp | 4 | 209.540 | -7.76 (0.11) | -6.09 (0.41) | 1466 | 1398 | 1500 | 2000 | 1084 | 534 | 203 | 0.10 | 52.7 | 2833 |
| 128x256_mask | 4 | 209.199 | -7.91 (0.20) | -5.77 (0.35) | 1474 | 1397 | 1500 | 2000 | 1101 | 536 | 204 | 0.10 | 52.8 | 2837 |

![m384](fig_m384_m384_sclk1750.png)

Run `m384_sclk1800` on 0000:65:00.0 (amd-smi 2): warm-up settled after 100 s (5 rounds, PPT 1.00), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 199.263 | baseline | baseline | 1627 | 1579 | 1500 | 2000 | 1401 | 708 | 208 | 1.00 | 63.1 | 2968 |
| 256x256_mask | 4 | 189.977 | -4.66 (0.23) | -1.17 (0.52) | 1687 | 1664 | 1500 | 2000 | 1401 | 697 | 213 | 1.00 | 64.6 | 3113 |
| 128x256_clamp | 4 | 191.681 | -3.81 (0.17) | +3.73 (0.61) | 1755 | 1732 | 1500 | 2000 | 1402 | 703 | 212 | 1.00 | 62.5 | 3096 |
| 128x256_mask | 4 | 191.692 | -3.80 (0.22) | +3.71 (0.53) | 1754 | 1730 | 1500 | 2000 | 1402 | 703 | 212 | 1.00 | 62.5 | 3095 |

![m384](fig_m384_m384_sclk1800.png)

Run `m384_sclk2080` on 0000:65:00.0 (amd-smi 2): warm-up settled after 80 s (4 rounds, PPT 0.70), then 4 measured rounds of 5 s blocks.

| tile and fill | rounds | us per dispatch | vs 256x256_clamp % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256x256_clamp | 4 | 198.635 | baseline | baseline | 1624 | 1587 | 1500 | 2000 | 1401 | 709 | 208 | 1.00 | 62.8 | 2978 |
| 256x256_mask | 4 | 189.562 | -4.57 (0.11) | +0.72 (0.33) | 1714 | 1662 | 1500 | 2000 | 1399 | 695 | 213 | 0.96 | 61.1 | 3120 |
| 128x256_clamp | 4 | 191.628 | -3.53 (0.07) | +2.62 (0.28) | 1727 | 1688 | 1500 | 2000 | 1345 | 658 | 211 | 0.38 | 60.6 | 3096 |
| 128x256_mask | 4 | 191.662 | -3.51 (0.12) | +2.80 (0.27) | 1730 | 1689 | 1500 | 2000 | 1346 | 659 | 211 | 0.39 | 60.7 | 3095 |

![m384](fig_m384_m384_sclk2080.png)

