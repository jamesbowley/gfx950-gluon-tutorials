# Tile choice against the data it is tuned with (MI355X)

Each data and tile has its own rotating ring. relu2: the activations only, 90% zeros, the nonzero values squared; the weights stay normal.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## nh8_down_m4096

Nemotron-H-8B down projection: M 4096 x N 4096 x K 21504, AITER a16w16.

Run `nh8_down_m4096` on 0000:15:00.0 (amd-smi 1): warm-up settled after 120 s (2 rounds, PPT 0.87), then 4 measured rounds of 5 s blocks.

| data and tile | rounds | us per dispatch | vs bf16_randn_256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_randn_256x256 | 4 | 465.328 | baseline | baseline | 1730 | 1608 | 1500 | 2000 | 1401 | 813 | 111 | 1.00 | 75.1 | 829 |
| bf16_randn_256x128 | 4 | 567.673 | +21.99 (0.36) | +29.76 (0.76) | 1840 | 1737 | 1500 | 2000 | 1401 | 818 | 112 | 1.00 | 75.4 | 834 |
| bf16_randn_128x256 | 4 | 576.409 | +23.87 (0.33) | +31.28 (0.74) | 1833 | 1737 | 1500 | 2000 | 1401 | 802 | 117 | 1.00 | 74.8 | 940 |
| bf16_randn_128x128 | 4 | 667.782 | +43.51 (0.32) | +56.00 (0.79) | 1881 | 1772 | 1500 | 2000 | 1401 | 817 | 103 | 1.00 | 75.3 | 679 |
| bf16_relu2_256x256 | 4 | 416.851 | -10.42 (0.30) | -1.35 (0.73) | 1905 | 1804 | 1500 | 2000 | 1399 | 823 | 116 | 0.96 | 75.3 | 926 |
| bf16_relu2_256x128 | 4 | 541.598 | +16.39 (0.25) | +40.86 (0.78) | 2094 | 2006 | 1500 | 2000 | 1361 | 807 | 114 | 0.42 | 73.7 | 875 |
| bf16_relu2_128x256 | 4 | 555.714 | +19.42 (0.33) | +42.46 (0.82) | 2064 | 1992 | 1500 | 2000 | 1378 | 799 | 118 | 0.62 | 73.8 | 975 |
| bf16_relu2_128x128 | 4 | 643.998 | +38.40 (0.36) | +68.45 (1.10) | 2106 | 2017 | 1500 | 2000 | 1370 | 808 | 105 | 0.43 | 73.9 | 705 |
| fp16_randn_256x256 | 4 | 488.972 | +5.08 (0.13) | +0.88 (0.58) | 1661 | 1528 | 1500 | 2000 | 1401 | 809 | 110 | 1.00 | 74.5 | 789 |
| fp16_randn_256x128 | 4 | 580.955 | +24.85 (0.24) | +24.53 (0.44) | 1726 | 1594 | 1500 | 2000 | 1401 | 807 | 112 | 1.00 | 74.9 | 817 |
| fp16_randn_128x256 | 4 | 588.947 | +26.57 (0.35) | +24.77 (0.65) | 1705 | 1591 | 1500 | 2000 | 1401 | 789 | 116 | 1.00 | 74.6 | 920 |
| fp16_randn_128x128 | 4 | 682.445 | +46.66 (0.30) | +49.97 (0.65) | 1769 | 1664 | 1500 | 2000 | 1401 | 804 | 103 | 1.00 | 74.9 | 665 |

![nh8_down_m4096](fig_nh8_down_m4096.png)

