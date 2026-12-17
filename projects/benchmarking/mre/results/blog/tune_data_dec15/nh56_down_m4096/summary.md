# Tile choice against the data it is tuned with (MI355X)

Each data and tile has its own rotating ring. relu2: the activations only, 90% zeros, the nonzero values squared; the weights stay normal.

Quick mode: every condition in one process, interleaved in shuffled rounds of 5 s blocks after a warm-up on the same mix, so all conditions run at the mix's temperature, not each its own. Effects well above 0.5% are safe; smaller ones need --full (one process per condition, its own warm-up).

## nh56_down_m4096

Nemotron-H-56B down projection: M 4096 x N 8192 x K 32768, AITER a16w16.

Run `nh56_down_m4096` on 0000:85:00.0 (amd-smi 4): warm-up settled after 120 s (2 rounds, PPT 0.80), then 4 measured rounds of 5 s blocks.

| data and tile | rounds | us per dispatch | vs bf16_randn_256x256 % (95%) | cycles vs base % (95%) | clock MHz | slowest XCD MHz | FCLK MHz | UCLK MHz | socket W | XCD W | HBM W | PPT | socket C | HBM GB/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bf16_randn_256x256 | 4 | 1378.508 | baseline | baseline | 1762 | 1708 | 1500 | 2000 | 1401 | 820 | 116 | 1.00 | 68.4 | 828 |
| bf16_randn_256x128 | 4 | 1775.069 | +28.77 (0.15) | +45.96 (0.21) | 1997 | 1936 | 1500 | 2000 | 1401 | 828 | 120 | 0.99 | 68.6 | 912 |
| bf16_randn_128x256 | 4 | 1858.368 | +34.81 (0.26) | +55.90 (0.68) | 2038 | 1981 | 1500 | 2000 | 1390 | 816 | 119 | 0.86 | 68.1 | 902 |
| bf16_randn_128x128 | 4 | 2053.830 | +48.99 (0.23) | +60.30 (0.88) | 1896 | 1814 | 1500 | 2000 | 1401 | 789 | 131 | 0.99 | 66.8 | 1103 |
| bf16_relu2_256x256 | 4 | 1331.920 | -3.38 (0.18) | +12.68 (0.30) | 2055 | 1996 | 1500 | 2000 | 1371 | 819 | 117 | 0.52 | 68.0 | 857 |
| bf16_relu2_256x128 | 4 | 1732.644 | +25.69 (0.17) | +64.46 (0.36) | 2306 | 2257 | 1500 | 2000 | 1363 | 825 | 121 | 0.44 | 67.9 | 941 |
| bf16_relu2_128x256 | 4 | 1812.711 | +31.50 (0.26) | +61.60 (0.53) | 2166 | 2113 | 1500 | 2000 | 1290 | 751 | 120 | 0.03 | 65.1 | 925 |
| bf16_relu2_128x128 | 4 | 1967.955 | +42.76 (0.28) | +78.79 (0.51) | 2207 | 2165 | 1500 | 2000 | 1395 | 801 | 132 | 0.86 | 67.2 | 1142 |
| fp16_randn_256x256 | 4 | 1445.352 | +4.85 (0.16) | -1.15 (0.28) | 1661 | 1573 | 1500 | 2000 | 1401 | 805 | 114 | 1.00 | 68.1 | 791 |
| fp16_randn_256x128 | 4 | 1831.643 | +32.87 (0.19) | +40.25 (0.39) | 1860 | 1786 | 1500 | 2000 | 1401 | 822 | 119 | 0.99 | 68.1 | 886 |
| fp16_randn_128x256 | 4 | 1866.283 | +35.38 (0.30) | +43.10 (0.79) | 1863 | 1792 | 1500 | 2000 | 1401 | 810 | 120 | 0.99 | 68.0 | 898 |
| fp16_randn_128x128 | 4 | 2116.170 | +53.51 (0.24) | +57.33 (0.44) | 1806 | 1734 | 1500 | 2000 | 1401 | 781 | 130 | 1.00 | 67.1 | 1082 |

![nh56_down_m4096](fig_nh56_down_m4096.png)

